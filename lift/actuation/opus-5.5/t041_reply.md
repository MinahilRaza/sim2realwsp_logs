HYPOTHESIS: The target environment applies actions about 2 control steps (~100 ms) late. The policy is tuned for an immediate response, so its closed loop rings: joint velocities oscillate, and they leak into the gripper output through the joint_vel inputs (57.7% of the gripper pre-activation variance during descent in target vs 4.2% in training).

Run 40 decomposed the gripper (a7) pre-activation during descent by input group. In target, joint_vel explains about 58% of its variance; in training it explains about 4%. So the delay-induced arm oscillation is probably what disturbs the gripper decision. My notes stop at run 8, so I first need to rebuild the per-episode picture of how the four target failures (eps 1, 2, 4, 15) actually fail. I will look at grasp contact inferred from the reward, lift timing, final cube height, gripper sign changes and joint-velocity oscillation, comparing failures, target successes and matched training episodes. If failures show repeated grasp/release cycles or premature closing while velocities oscillate, the hypothesis holds. If they instead show slow-but-clean motion that runs out of time, the main problem is sluggishness rather than oscillation.

```python
import numpy as np, pandas as pd
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
F = OBS_FIELDS
def ep_summary(D, idxs):
    rows=[]
    for e in idxs:
        o=D['obs'][e]; a=D['actions'][e]; r=D['rewards'][e]
        d=np.linalg.norm(o[:, F['gripper_to_cube_pos']],axis=1)
        reach=1-np.tanh(10*d)
        g = np.full(500,np.nan); g[:-1]=2.25*r[:-1]-reach[1:]
        grasp = (g>0.12)&(r[:-1]<0.999) if False else None
        gg=np.zeros(500,bool); gg[:-1]=(2.25*r[:-1]-reach[1:]>0.12)&(r[:-1]<0.999)
        z=o[:, F['cube_pos']][:,2]
        lifted=np.where(z>0.84)[0]
        sgn=np.sign(a[:,7]); flips=int(np.sum(sgn[1:]!=sgn[:-1]))
        jv=o[:, F['joint_vel']]
        rows.append(dict(ep=e, succ=int(D['success'][e]), ret=round(float(D['episode_return'][e]),1),
            t_reach=int(np.argmax(d<0.02)) if (d<0.02).any() else -1,
            t_grasp=int(np.argmax(gg)) if gg.any() else -1, n_grasp=int(gg.sum()),
            t_lift=int(lifted[0]) if len(lifted) else -1, n_lift=len(lifted),
            zmax=round(float(z.max()),3), zend=round(float(z[-1]),3),
            a7flips=flips, a7_close_frac=round(float((a[:,7]>0).mean()),2),
            jv_rms=round(float(np.sqrt((jv**2).mean())),3),
            a_sat=round(float((np.abs(a[:,:7])>0.99).mean()),2)))
    return pd.DataFrame(rows).set_index('ep')
pd.set_option('display.width',250)
print("TARGET"); print(ep_summary(tg, range(20)).to_string())
print("TRAIN (matched)"); print(ep_summary(tr, range(20)).to_string())
```