HYPOTHESIS: the target arm's velocity and acceleration signals are weaker than in training (about 0.7x for velocity and 0.5x for acceleration) and 2 steps late. The policy reads those signals as damping and as a gripper-timing cue, so it closes the gripper too early and too far from the carton.

On joint_vel the policy has damping-like feedback on joints 0, 2 and 4 (negative d a_j). Raising joint velocity also changes a7 strongly, by 0.1-0.25 per 0.1 rad/s. The target velocities and accelerations are lower, so it misreads progress. I will test the first candidate edit by scaling what the network sees in the joint_vel and joint_acc channels by factors (1/0.71 and 2) on target observations only (no saving yet). The check is the pre-grasp relationship between a7 and the distance to the carton. In training the close command comes only below roughly 6-9 cm. If the rescaled policy on target observations closes at the same distances as the original policy on training observations, that supports the hypothesis.

```python
import numpy as np
m = NORM['obs_mean']; s = np.sqrt(NORM['obs_var']+NORM['epsilon'])
def scaled_W(vel_f=1.0, acc_f=1.0, W_in=None):
    Wn = {k:v.copy() for k,v in (W_in or current_weights()).items()}
    W0=Wn['W0']; b0=Wn['b0']; W0o=W0.copy()
    for idx,f in [(range(35,42),vel_f),(range(42,49),acc_f)]:
        for i in idx:
            W0[:,i]=f*W0o[:,i]
            b0 += W0o[:,i]*(f-1.0)*m[i]/s[i]
    return Wn
def dist_obs(O): return np.linalg.norm(O[...,49:52]-O[...,7:10],axis=-1)
def pre_grasp_mask(ph, n):   # steps before first grasp (or all if never), carton still on floor
    g = ph[:,:,1]
    first = np.where(g.any(1), g.argmax(1), n)
    return np.arange(n)[None,:] < first[:,None]
bins=[0,0.06,0.08,0.10,0.13,0.17,0.25]
def curve(O,P,mask):
    d=dist_obs(O)[mask]; a=P[mask][:,7]
    row=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        k=(d>=lo)&(d<hi); row.append((a[k]>0).mean() if k.sum()>0 else np.nan)
    return np.round(row,2)
Otr=O_trall; Ptr_all=acts(Otr)
mtr=pre_grasp_mask(tr['phases'],500); mtg=pre_grasp_mask(tg['phases'],500)
print('dist bins',bins)
print('TRAIN orig   frac a7>0 :',curve(Otr,Ptr_all,mtr))
print('TARGET orig  frac a7>0 :',curve(O_tg,acts(O_tg),mtg))
for vf,af in [(1.4,1.0),(1.0,2.0),(1.4,2.0),(1.4,1.5),(1.7,2.0),(2.0,2.0)]:
    Ws=scaled_W(vf,af)
    P=policy_act(Ws,O_tg.reshape(-1,64)).reshape(20,500,8)
    print(f'TARGET vel x{vf} acc x{af}:',curve(O_tg,P,mtg), ' mean a7 diff from orig', np.abs(P[...,7]-A_tg[...,7]).mean().round(3))
```