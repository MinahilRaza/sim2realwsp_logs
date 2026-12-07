HYPOTHESIS: The policy's lift onset is timed by cues other than robot0's actual finger position, so with a slower robot0 gripper the arm lifts before the fingers reach the handle; the repair must make the lift depend on robot0's finger closure or make robot0 close earlier.

The last run timed out because I called the forward pass thousands of times one observation at a time; the kernel restarted. I re-create the setup (data, timing table, lift direction) in a compact form, with a batched numpy forward pass, and repeat the field-replacement sensitivity analysis at the lift onset in a single batched call. I also update notes.md with the findings so far.

```python
import numpy as np, pandas as pd, os, shutil
np.set_printoptions(precision=4, suppress=True, linewidth=200); pd.set_option('display.width',250)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True); tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
seeds_tg = tg['seed']; F = OBS_FIELDS; ph_tr=tr['phases']; ph_tg=tg['phases']
def fld(obs, name): return obs[..., F[name]]
W = {n: load(n) for n in NAMES}
mu=np.asarray(NORM['obs_mean']); var=np.asarray(NORM['obs_var']); eps=float(NORM['epsilon']); cl=float(NORM['clip_obs'])
def fwd(Wd, obs):
    x=np.clip((obs-mu)/np.sqrt(var+eps),-cl,cl)
    p0=x@Wd['W0'].T+Wd['b0']; h0=np.tanh(p0); p1=h0@Wd['W1'].T+Wd['b1']; h1=np.tanh(p1); out=h1@Wd['W2'].T+Wd['b2']
    return x,p0,h0,p1,h1,out
def act(Wd, obs): return np.clip(fwd(Wd,obs)[5],-1,1)
# sanity check vs provided policy_act on a few obs
chk = np.abs(act(W, tr['obs'][0][:50]) - policy_act(W, tr['obs'][0][:50])).max(); print('fwd check', chk)
def timing(obs, acts, ph):
    rows=[]
    for e in range(obs.shape[0]):
        o=obs[e]; a=acts[e]; potz=fld(o,'pot_pos')[:,2]; g0=fld(o,'robot0_gripper_qpos')[:,0]; g1=fld(o,'robot1_gripper_qpos')[:,0]
        def onset(sig, thr=5):
            for t in range(10,490):
                if sig[t:t+thr].all(): return t
            return -1
        rows.append(dict(close0=onset(a[:,7]>0), close1=onset(a[:,15]>0), fing0=onset(g0<0.025,3), fing1=onset(g1<0.025,3), lift=onset(potz>0.875,3)))
    return pd.DataFrame(rows)
T_tr=timing(tr['obs'],tr['actions'],ph_tr); T_tg=timing(tg['obs'],tg['actions'],ph_tg)
dirs=[tr['actions'][e][int(T_tr.lift[e]):int(T_tr.lift[e])+15].mean(0)-tr['actions'][e][int(T_tr.close0[e])-5:int(T_tr.close0[e])].mean(0) for e in range(100) if T_tr.lift[e]>0 and T_tr.close0[e]>5]
lift_dir=np.mean(dirs,0)
def lift_proj(a): return np.stack([a[...,:7]@lift_dir[:7], a[...,8:15]@lift_dir[8:15]],-1)
ok=[e for e in range(100) if T_tr.lift[e]>8]
O_l=np.stack([tr['obs'][e][int(T_tr.lift[e])] for e in ok]); O_p=np.stack([tr['obs'][e][int(T_tr.lift[e])-8] for e in ok])
base=lift_proj(act(W,O_l)); print('mean lift proj at l-8', lift_proj(act(W,O_p)).mean(0).round(2), 'at l', base.mean(0).round(2))
rows={}
for f in F:
    O2=O_l.copy(); O2[:,F[f]]=O_p[:,F[f]]
    rows[f]=(lift_proj(act(W,O2))-base).mean(0)
S=pd.DataFrame(rows,index=['r0_lift_change','r1_lift_change']).T
print(S.round(3).sort_values('r0_lift_change').to_string())
open('/work/notes.md','a').write("""
## Runs 3-9
- robot0 gripper finger speed ~0.55x training in free motion (opening increments 0.0019/step vs 0.0035); robot1 unchanged. Final grip width under load similar => likely slower gripper command ramp / slower actuator, not weaker.
- command->fingers<0.025 lag: train 7 steps both robots; target robot0 ~10 (9-15), robot1 ~6.
- Mechanism (seeds 65,72): close commanded at d0~1cm, lift starts ~12 steps after close command regardless of finger state; in target fingers still at 0.018-0.024 when eef rises -> fingers close on nothing, policy opens and retries. Seeds 73,79,56: marginal grasp (grasp0 flag off, d0 2.5cm) slips out later (finger snap shut, then policy opens both grippers).
- Counterfactual at lift onset (train): setting g0q open reduces r0 lift projection by 0.53 of 2.24 (partial dependence); g1q less.
- lift_dir dominated by joint1 negative (-1.6 both arms), joint3 +0.7, joint6 +1.0.
""")
```