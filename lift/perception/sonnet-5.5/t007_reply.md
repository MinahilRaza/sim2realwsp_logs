HYPOTHESIS: the target's cube_pos and gripper_to_cube_pos observations carry a +1 cm bias in x and per-step noise of about 3 mm, and these corrupt the policy's grasp and hold.

At step 0 the per-episode difference in cube z has a std of 3 mm even though the cube size is identical, which a physical placement difference would not produce. That points to observation noise. If so, the cube position should jitter from step to step while the cube sits still on the table, and the jitter should be absent in training. I'll check the within-episode cube-position variance during the initial static phase in both datasets. I'll also compare g2c during the hold phase, to separate a sensor bias from a physical shift.

```python
# static phase: cube hasn't been touched (first 20 steps); within-episode std of cube pos, and of its step-to-step diffs
for nm,O in [('train',O_tr),('target',O_tg)]:
    seg = O[:,:20,0:3]
    print(nm,'within-ep std of cube pos (t<20):', seg.std(1).mean(0).round(5), ' step diff std:', np.diff(seg,axis=1).std(axis=(0,1)).round(5))
    seg = O[:,:20,3:7]
    print(nm,'cube quat within-ep std:', seg.std(1).mean(0).round(5))
    seg = O[:,:20,7:10]
    print(nm,'g2c within-ep std:', seg.std(1).mean(0).round(5))
# noise in cube xyz vs eef distance? Is noise there throughout (e.g. t in 300..500 when cube held / on table)?
for nm,O in [('train',O_tr),('target',O_tg)]:
    seg = O[:,300:340,0:3]
    print(nm,'t=300..340 step-diff std cube:', np.diff(seg,axis=1).std(axis=(0,1)).round(5),
          ' eef:', np.diff(O[:,300:340,45:48],axis=1).std(axis=(0,1)).round(5))
# hold-phase g2c comparison: successful episodes, t=300..500 mean
ts = slice(300,500)
sm_tr = tr['success'].astype(bool); sm_tg = tg['success'].astype(bool)
print('hold g2c mean train(all succ):', O_tr[sm_tr][:,ts,7:10].mean((0,1)).round(4), ' target succ:', O_tg[sm_tg][:,ts,7:10].mean((0,1)).round(4))
# matched pairs both succeeding
both = sm_tg & sm_tr[:20]
print('matched both-succ diff of g2c in hold:', (O_tg[both][:,ts,7:10]-O_tr[:20][both][:,ts,7:10]).mean((0,1)).round(4))
print('matched both-succ diff of cube-eef computed:', ((O_tg[both][:,ts,0:3]-O_tg[both][:,ts,45:48])-(O_tr[:20][both][:,ts,0:3]-O_tr[:20][both][:,ts,45:48])).mean((0,1)).round(4))
```