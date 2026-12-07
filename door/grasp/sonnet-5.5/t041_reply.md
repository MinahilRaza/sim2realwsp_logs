HYPOTHESIS: unknown. The target environment probably differs in dynamics (controller response, handle or latch stiffness, or door placement), but my notes from the earlier runs hold nothing usable, so I'm re-running the diagnosis from the raw data.

The last output compared two groups (env 0 = training, env 1 = target) on quantities I can't reconstruct (p, a7m, sgn, q1eq), and my notes are almost empty. I'm not building on it. I'll rebuild the diagnosis compactly: success rate and return per environment, reward components over time, the phase where target episodes stall, and how far the joints actually move for a given commanded action (a 0.05·a step) in each environment. If the target's response per unit action differs, that points to a controller or dynamics change. If handle or hinge behaviour differs while the joint response matches, it points to the door itself. Whichever it is, I'll write it into the notes immediately.

```python
import numpy as np, pandas as pd
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
print('train succ', tr['success'].mean(), 'ret', tr['episode_return'].mean())
print('target succ', tg['success'].mean(), 'ret', tg['episode_return'].mean())
print('target succ per ep', tg['success'].astype(int))
print('train first20 succ', tr['success'][:20].astype(int), tr['episode_return'][:20].mean())
F = OBS_FIELDS
def fld(d, name): return d['obs'][:, :, F[name]]
for nm, d in [('train20', {k: tr[k][:20] for k in ['obs','actions','rewards']}), ('target', {k: tg[k] for k in ['obs','actions','rewards']})]:
    h = fld(d,'hinge_qpos')[...,0]; hq = fld(d,'handle_qpos')[...,0]
    dist = np.linalg.norm(fld(d,'handle_to_eef_pos'),axis=-1)
    print(nm, 'hinge max mean', h.max(1).mean(), 'handle |q| max mean', np.abs(hq).max(1).mean(), 'min dist mean', dist.min(1).mean())
    for t in [0,25,50,100,150,200,300,499]:
        print('  t',t,'dist %.3f handle %.3f hinge %.3f grip %.3f rew %.3f'%(dist[:,t].mean(), hq[:,t].mean(), h[:,t].mean(), d['actions'][:,t,7].mean(), d['rewards'][:,t].mean()))
# action response: dq vs 0.05*a
def resp(d, idx):
    q = d['obs'][idx][:,:,F['joint_pos']]; a = d['actions'][idx][:,:,:7]
    dq = q[:,1:]-q[:,:-1]
    cmd = 0.05*np.clip(a[:,:-1],-1,1)
    out=[]
    for j in range(7):
        x=cmd[:,:,j].ravel(); y=dq[:,:,j].ravel()
        out.append((x@y)/(x@x))
    return np.array(out)
print('gain train(all100)', resp(tr, slice(None)).round(3))
print('gain train(20)', resp({'obs':tr['obs'][:20],'actions':tr['actions'][:20]}, slice(None)).round(3))
print('gain target', resp(tg, slice(None)).round(3))
```