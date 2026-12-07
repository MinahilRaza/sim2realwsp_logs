HYPOTHESIS: the policy times its gripper from the joint-velocity profile; the target arm's 2-step delay and ~0.72× speed make the slow descent read as "arrival", so the gripper closes too high/off-centre (toppling or corner-grasping the carton); reading velocities on the training scale (W0 velocity columns ×1/0.72) should restore the timing.

On recorded target states the velocity rescale (×1.39) removes or delays the premature commitments: ep 2 48→131 (d_z 0.089→0.042), ep 16 56→153 (0.103→0.015), ep 1 138→156, ep 9 82→109 (0.074→0.025), while on the 100 training episodes the commit step is unchanged (median shift 0, 90th percentile 6 steps) and the commit height stays 0.053–0.055 m, so training behaviour is preserved. Two episodes (10, 15) still commit high (d_z ≈0.10) after the edit; I will inspect their time series (height, vertical speed, joint velocities, descent-joint commands, pre7 original vs edited) to see whether the hand was hovering there (velocity ≈0, so no velocity cue to rescale) and what makes the policy stop descending in those states — this decides whether a second component (e.g. the gripper-state or acceleration pathway) needs attention or whether these states would not arise under the edited closed loop.

```python
W_=cands2['vel1.39']
for e in [10,15]:
    t0,t1=30,70; o=tg['obs'][e]; a=tg['actions'][e]
    p_o=pre7(o[t0:t1],W); p_n=pre7(o[t0:t1],W_); an=policy_act(W_,o[t0:t1])
    dz=o[t0:t1,ep_pos][:,2]-o[t0:t1,mp][:,2]; dxy=np.linalg.norm(o[t0:t1,ep_pos][:,:2]-o[t0:t1,mp][:,:2],axis=1)
    vz=np.gradient(o[:,ep_pos][:,2])*20
    print(f'=== target ep {e}  t | dz dxy vz | fing | pre7 orig new | a1 a3 a5 rec | a1 a3 a5 new | joint vel 1,3,5')
    for i,t in enumerate(range(t0,t1,2)):
        j=t-t0
        print(f'{t:3d} | {dz[j]:.3f} {dxy[j]:.3f} {vz[t]:+.3f} | {o[t,gq][0]:.4f} | {p_o[j]:+5.1f} {p_n[j]:+5.1f} | {a[t,1]:+.1f} {a[t,3]:+.1f} {a[t,5]:+.1f} | {an[j,1]:+.1f} {an[j,3]:+.1f} {an[j,5]:+.1f} | {o[t,jv][1]:+.2f} {o[t,jv][3]:+.2f} {o[t,jv][5]:+.2f}')
# matched training ep 10 and 15 for comparison (first commit 61 and 61)
for e in [10,15]:
    o=tr['obs'][e]; a=tr['actions'][e]; print(f'=== train ep {e}: t dz dxy vz fing a7 | jv 1,3,5')
    for t in range(40,70,3):
        dz=o[t,ep_pos][2]-o[t,mp][2]; dxy=np.linalg.norm(o[t,ep_pos][:2]-o[t,mp][:2]); vz=(o[min(t+1,499),ep_pos][2]-o[t-1,ep_pos][2])*10
        print(f'{t:3d} {dz:.3f} {dxy:.3f} {vz:+.3f} {o[t,gq][0]:.4f} {a[t,7]:+.2f} | {o[t,jv][1]:+.2f} {o[t,jv][3]:+.2f} {o[t,jv][5]:+.2f}')
```