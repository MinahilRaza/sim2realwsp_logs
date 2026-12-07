HYPOTHESIS: The target environment has stiff, rigid cube contacts (training contacts were soft enough for the fingers to sink ~1.3 cm into the cube), so grasps that the policy learned to make without yaw alignment or precise centring pop out, wedge or end in frozen/asymmetric hold states the network never saw in training.

The last run showed that scaling the pathway tested (k) does raise the lateral-correction slope (0.012→0.167 mm/4steps per mm offset) but the notes record that this came with premature closing, so it was rejected. Before trying further edits I want to quantify, per episode, the grasp geometry (relative yaw folded to ±45°, lateral offset, finger asymmetry) at the moment of closing and the outcome, for both environments, to see (i) whether the policy aligns yaw at all and (ii) which geometric variable best separates target pop-outs/wedges from clean holds. I will also check the ep6-type failure (asymmetric hold) with a counterfactual: symmetrising the finger positions (same separation, zero mean) in the hold observations should make the policy lift if asymmetry is the cause. If relyaw at grasp is uniform in training, yaw alignment is unlearned; if symmetrising ep6's fingers produces a lift command, a symmetric-gripper input edit is a candidate fix.

```python
import numpy as np, json, os
tr = np.load('/data/train_rollouts.npz'); tg = np.load('/data/target_rollouts.npz')
otr, atr = tr['obs'], tr['actions']; otg, atg = tg['obs'], tg['actions']
def yaw(q):  # q: (...,4) x,y,z,w
    x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
def fold90(a):  # fold angle (rad) to [-45,45] deg
    d = np.degrees(a); return (d+45)%90-45
def grasp_stats(obs, act, e):
    o=obs[e]; a=act[e]
    sep = o[:,56]-o[:,57]; asym = o[:,56]+o[:,57]
    cz = o[:,2]
    # first closing: a_grip>0 for 3 consecutive steps while eef within 3cm of cube
    d = np.linalg.norm(o[:,7:10],axis=1)
    close = np.where((a[:,7]>0)&(np.roll(a[:,7],-1)>0)&(np.roll(a[:,7],-2)>0)&(d<0.03))[0]
    t = close[0] if len(close) else -1
    ry = fold90(yaw(o[:,3:7])-yaw(o[:,48:52]))
    lift_t = np.where(cz>0.84)[0]; first_lift = lift_t[0] if len(lift_t) else -1
    # pop-out: lifted then dropped
    drops = np.where((cz[:-1]>0.84)&(cz[1:]<0.84))[0]
    return dict(t_close=t, relyaw=ry[t] if t>=0 else np.nan, off=o[t,7:9]*1000 if t>=0 else [np.nan]*2,
                first_lift=first_lift, n_drops=len(drops), final_z=cz[-1], min_sep=sep.min(), asym_hold=asym[300:].mean(), succ=cz[-1]>0.84)
print("TARGET")
for e in range(20):
    s=grasp_stats(otg,atg,e); print(e, {k:(np.round(v,3) if not isinstance(v,(bool,np.bool_)) else v) for k,v in s.items()})
print("TRAIN relyaw at close (deg), success:")
rys=[];succ=[]; offs=[]
for e in range(100):
    s=grasp_stats(otr,atr,e); rys.append(s['relyaw']); succ.append(s['succ']); offs.append(np.linalg.norm(s['off']))
rys=np.array(rys); succ=np.array(succ); offs=np.array(offs)
print("hist relyaw (bins of 15deg from -45):", np.histogram(rys[~np.isnan(rys)], bins=np.arange(-45,46,15))[0])
print("train fail eps relyaw:", np.round(rys[~succ],1), " offs:", np.round(offs[~succ],1))
print("train succ offs pct:", np.nanpercentile(offs[succ],[50,90,99]))
# counterfactual on ep6 target hold: symmetrise fingers
W={n:load(n) for n in NAMES}
o6 = otg[6,300:500].copy()
a_orig = policy_act(W,o6)
o6s=o6.copy(); sep=o6[:,56]-o6[:,57]; o6s[:,56]=sep/2; o6s[:,57]=-sep/2
a_sym = policy_act(W,o6s)
print("ep6 hold fingers", o6[0,56:58], "eef z", o6[0,47], "cube z", o6[0,2])
print("orig action mean", np.round(a_orig.mean(0),3)); print("sym  action mean", np.round(a_sym.mean(0),3))
```