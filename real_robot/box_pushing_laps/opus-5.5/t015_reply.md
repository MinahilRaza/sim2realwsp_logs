HYPOTHESIS: There are two actuation differences. (1) The base velocity command is clipped to ±0.15 instead of passing up to 0.3, with extra latency. (2) The shoulder pitch sh1 settles about 0.12 rad lower than in training for the same saturated command (the policy sees sh1_rel ≈ 0.41 vs 0.53), which puts the forearm about 6 cm lower relative to the box centre (ee_z 0.08 vs 0.14 m).

On the robot the arm follows the arm-control stage's reference almost exactly (ref − q ≈ 0). The policy commands sh1 near its maximum (+0.6 rad rel) in both environments. Yet the target arm reaches only about 0.41 rel vs 0.53 in training, so the reduced sh1 comes from somewhere in the command path between act_arm and arm_ref. Next I'll compare act_arm vs arm_target_abs (a possible clamp in the target controller) and arm_target_abs vs arm_ref, joint by joint. I'll also check the maxima of measured sh1 in both environments, to see whether there is a hard ceiling or a soft sag. A flat ceiling in arm_target_abs or arm_ref would be a joint-limit change in the target controller. A soft difference would point to the arm-control network's inputs (e.g. the clipped velocity) changing its output.

```python
for k in [0,5,8]:
    p,c=P[k],C[k]
    aa=cols(p,'act_arm',6); ta=cols(c,'arm_target_abs',6); ref=cols(c,'wrapper_out.arm_ref',7)[:,:6]; aq=cols(c,'arm_q',7)[:,:6]
    print(k,'act_arm max',np.round(np.nanmax(aa,0),3),'min',np.round(np.nanmin(aa,0),3))
    print(k,'tgt_abs max',np.round(np.nanmax(ta,0),3),'min',np.round(np.nanmin(ta,0),3), 'max|act-tgt|',np.round(np.nanmax(np.abs(aa-ta),0),3))
    print(k,'arm_ref max',np.round(np.nanmax(ref,0),3),'min',np.round(np.nanmin(ref,0),3))
    print(k,'arm_q   max',np.round(np.nanmax(aq,0),3),'min',np.round(np.nanmin(aq,0),3))
# training: absolute arm q range
aqall=np.concatenate([T['arm_q'][e,:int(T['length'][e]),:6] for e in range(100)])
print('train arm_q max',np.round(aqall.max(0),3),'min',np.round(aqall.min(0),3))
print('train arm_q sh1 percentiles',np.round(np.percentile(aqall[:,1],[50,90,99]),3))
aqt=np.concatenate([cols(c,'arm_q',7)[:,:6] for c in C])
print('target arm_q sh1 percentiles',np.round(np.percentile(aqt[:,1],[50,90,99]),3))
```