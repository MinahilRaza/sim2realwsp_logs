HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

remap_h with parts=('j',) applies a constant joint shift dq = dq_mn.mean(0)·dzh/0.01 too. So remap_meandir is a purely constant input shift, plus a linear rotation of the cos/sin inputs, and it can be written exactly into W0/b0. The 0.62 vs 0.94 gap must therefore come from the joint shift vector: build_F2 defaults to DQ, which is apparently a different or stale direction, while the transform uses the mean of the "hand up 1 cm" IK solutions dq_mn. I will compare the two vectors, build F2 with the dq_mn-based shift, and check that its actions match the remap_meandir transform frame by frame, to rounding. Then I will rerun the surrogate on the weight edit; it should give about 0.94 target / 0.96 train if the explanation is right.

```python
dq_m = dq_mn.mean(0)*DZH/0.01
print('dq_mn shape', dq_mn.shape, 'dq_mn.mean*3.7', np.round(dq_m,4)); print('DQ               ', np.round(DQ,4))
print('dq_mn per-config std*3.7', np.round(dq_mn.std(0)*DZH/0.01,4))
# eef displacement each direction produces at grasp configs (FK check)
Qs = Qg[:50]
for lab, dv in [('DQ',DQ),('dq_m',dq_m)]:
    dp = fk_pos(Qs+dv)[0]-fk_pos(Qs)[0]
    print(lab, 'eef disp mean (mm)', np.round(1000*dp.mean(0),1), 'std', np.round(1000*dp.std(0),1))
W_F2m = build_F2(W_orig, dq=dq_m)
a_tf = policy_act(W_orig, remap_meandir(Oall)); a_w = policy_act(W_F2m, Oall)
print('weight edit vs transform: max |da|', float(np.abs(a_tf-a_w).max()))
for geom in ['target','train']:
    print(f"F2m weights {geom:6s}", surrogate_hd(W_F2m, None, geom))
print('grid F2m', surr_grid(W_F2m))
```