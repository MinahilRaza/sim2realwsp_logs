HYPOTHESIS: Two actuation differences: (1) the base velocity command is clipped to ±0.15 (training passes up to about 0.33) and has 2-4 times more latency; (2) on the robot, shoulder pitch sh1 never exceeds about 0.31 rad (ref ≤ 0.36), while in training it reaches 0.40-0.52 for the same saturated sh1 command, so the forearm sits about 6 cm lower relative to the box.

The policy commands sh1 = 0.46 rad (its maximum, clamped to 0.45) in both environments. On the robot the arm-control reference for sh1 stays at or below 0.36 rad and the measured sh1 at or below 0.31 rad (99th percentile 0.30), against a training median of 0.40 and 99th percentile of 0.465. So the cap arises between arm_target_abs and arm_ref, inside the arm-control stage. Next I'll compare the arm-control network's 12 outputs (training mid_out vs target low.policy.s.out.action), to see which output index carries the sh1 difference. I'll also test whether it depends on the velocity command: training steps with all |vel_command| ≤ 0.15 vs the rest. If sh1 in training stays high even when commands are small, the sh1 cap is a separate robot-side limit (calibration or safety limit) that the clip does not explain. If it drops for small commands, the clip is the common cause.

```python
mo = np.concatenate([T['mid_out'][e,:int(T['length'][e])] for e in range(100)])
lo = np.concatenate([cols(c,'low.policy.s.out.action',12) for c in C])
print('train mid_out mean',np.round(mo.mean(0),3)); print('target low out mean',np.round(lo.mean(0),3))
print('train mid_out std ',np.round(mo.std(0),3)); print('target low out std ',np.round(lo.std(0),3))
vc=np.concatenate([T['vel_command'][e,:int(T['length'][e])] for e in range(100)])
small=np.all(np.abs(vc)<=0.15,axis=1)
print('frac small',small.mean(),'train sh1 q median small/large', np.median(aqall[small,1]), np.median(aqall[~small,1]))
ta = np.concatenate([np.clip(T['actions'][e,:int(T['length'][e]),4],-1,1) for e in range(100)])
sat=ta>0.95
print('train sh1 q when sh1 cmd saturated', np.percentile(aqall[sat,1],[10,50,90]))
tq=np.concatenate([cols(c,'arm_q',7)[:,1] for c in C]); tga=np.concatenate([np.clip(G['actions'][k,:len(P[k]),4],-1,1) for k in range(16)])
print('target sh1 q when sat', np.percentile(tq[tga>0.95],[10,50,90]), 'frac sat train/target', sat.mean(), (tga>0.95).mean())
# correlation of each low output with sh1 ref in target
ref1=np.concatenate([cols(c,'wrapper_out.arm_ref',7)[:,1] for c in C])
print('corr low out vs sh1 ref', np.round([np.corrcoef(lo[:,i],ref1)[0,1] for i in range(12)],2))
```