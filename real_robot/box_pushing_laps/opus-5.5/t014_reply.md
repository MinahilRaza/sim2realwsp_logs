HYPOTHESIS: The confirmed actuation gap is the ±0.15 base velocity clip (training passes up to about 0.33), which distorts the direction of the policy's frequently saturated twist commands, plus 2-4 times more base latency. Arm tracking looks similar except for a possible sh1 offset that I still have to check.

Arm tracking lags and gains are close to training for sh0, el1 and wr0 (sh0 13 steps, gain 0.97 vs 13 and 0.93). The el0 target-vs-measured error is large in both environments (about 1.0-1.4 rad, so it comes from the arm-control stage, not the robot). But the sh1 error is 0.18 rad in every target rollout vs 0.06 in training. Next I'll compare the measured arm-pose distributions the policy sees (obs arm_q_rel, per joint) and the arm-control reference vs measured arm_q, in both environments. I'll also look at forearm height above ground and ee_to_box z, since a sh1 sag would lower or raise the forearm on the box face. If the target arm sits about 0.1-0.2 rad off in sh1 relative to the same commands, that is a second, arm-side difference. If the distributions match, the sh1 error is a tracking-measure artifact.

```python
def armstats_target():
    r=[]
    for k,(p,c) in enumerate(zip(P,C)):
        o=G['obs'][k,:len(p)]; ref=cols(c,'wrapper_out.arm_ref',7)[:,:6]; aq=cols(c,'arm_q',7)[:,:6]; tgt=cols(p,'act_arm',6)
        r.append(np.r_[o[:,9:14].mean(0), (tgt-aq)[:,:5].mean(0), (ref-aq)[:,:5].mean(0), o[:,21].mean()])
    return np.array(r)
A=armstats_target()
print('TARGET obs armq_rel mean | tgt-q mean | ref-q mean | ee_z')
print(np.round(A,3))
r=[]
for e in range(100):
    n=int(T['length'][e]); o=T['obs'][e,:n]; aq=T['arm_q'][e,:n]
    tgt=PUSH[:5]+np.clip(T['actions'][e,:n,3:8],-1,1)*np.array([0.6,0.6,0.8,0.8,0.6])
    r.append(np.r_[o[:,9:14].mean(0), (tgt-aq[:,:5]).mean(0), o[:,21].mean()])
r=np.array(r); print('TRAIN median over rollouts: obs armq_rel | tgt-q | ee_z'); print(np.round(np.median(r,0),3)); print(np.round(np.percentile(r,[10,90],0),3))
```