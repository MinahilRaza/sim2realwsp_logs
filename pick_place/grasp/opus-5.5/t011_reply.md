HYPOTHESIS: The target gripper ramps about 3x slower. The policy commands lift/carry (+60 mm/step toward the target bin) about 7 steps after the close command while the fingers are still at 0.066 m (seed 0), and in other episodes it dithers the gripper command, so the fingers never close before the arm moves on.

Seed 0 confirms a premature carry: dy jumps to +64 mm/step at width 0.066 m, ~12 steps before the fingers could reach the carton, which then tips over at step 93-95. Seed 3 shows a second pattern: the fingers stall at ~0.058 m, the gripper command starts alternating between +1 and -1 from step 112, and the hand keeps descending with dy oscillating ±50 mm/step. With a slow, sign-integrating ramp, that dithering means the fingers never squeeze. I'll look at the matched training episode for seed 3 over the same window. That shows whether the same oscillation happens in training but resolves quickly because the fingers close fast, or whether the target divergence starts with the stall at 0.058.

```python
def table_train(e_tr, t0, t1):
    rows=[]
    for t in range(t0,t1):
        o=O_tr[e_tr,t]
        rows.append((t, round(W_tr[e_tr,t],4), round(o[62]-o[63],4), round(IX_tr[e_tr,t,2]*1000,1), round(IX_tr[e_tr,t,1]*1000,1), round(IX_tr[e_tr,t,0]*1000,1), round(A_tr[e_tr,t,7],2), int(tr['phases'][e_tr,t,1]), round(o[9],3), round(o[51]-o[9],3)))
    return pd.DataFrame(rows,columns=['t','w','wvel','dz','dy','dx','a7','grasp','milk_z','eef_above_milk'])
print(table_train(3, 94, 125).to_string(index=False))
# carton yaw relative to gripper in seed 3 at step 99
print('m2e quat tg', O_tg[3,99,3:7], 'tr', Otr[3,99,3:7])
```