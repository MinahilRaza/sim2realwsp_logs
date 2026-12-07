HYPOTHESIS: The constant +1 cm world-x offset of the target's handle_pos sensor is the main cause of failure. It moves the gripper's x clearance at the handle (x_cross) from about 0.023 to about 0.012 m, into the region where the fingers collide and the gripper never opens. Removing it (Fix A) restores training-like clearance.

The clearance analysis quantifies the mechanism. True x clearance at the crossing point has a median of 0.023 in training (5–95%: 0.015–0.034) and 0.012 in the target (0.004–0.022), a shift of about 1.1 cm matching the bias. Combining both environments, every episode with clearance ≤ 0.010 failed to open the gripper (8/8, success 2/8 only through late escapes). For ≥ 0.020, all 71 episodes succeeded, including 34/34 in (0.026, 0.040]. Training's own (0.014, 0.017] bin had only 4/7 successes, which suggests low clearance also causes the partial-turn failures. Next I'll check whether all 6 training failures are low-clearance episodes and what drives the low tail (door rotation or placement). I'll also check how far above 0.03 success stays at 100%. If both hold, the policy's clean set point sits near the bottom of a safe band, and a small extra clearance margin could add robustness in both environments. If failures are unrelated to clearance, I'll keep the pure calibration.

```python
trR=R[R.env=='tr'].copy()
trR['rot']=np.arctan2(off_tr[:,1],off_tr[:,0]); trR['door_x']=o_tr[:,0,0]; trR['door_y']=o_tr[:,0,1]
print(trR[trR.succ==0][['ep','x_cross','z_cross','t_cross','hqmax','grip_after','rot']].round(3).to_string())
print('success rate by x_cross (train):')
print(trR.groupby(pd.cut(trR.x_cross,[-0.05,0.012,0.015,0.017,0.019,0.021,0.025,0.03,0.035,0.05]),observed=True).succ.agg(['size','mean']).round(2).T.to_string())
print('corr x_cross with rot %.2f, door_x %.2f, door_y %.2f, z_cross %.2f'%tuple(np.corrcoef(trR.x_cross.fillna(0),trR[c])[0,1] for c in ['rot','door_x','door_y','z_cross']))
print('max train x_cross', trR.x_cross.max().round(3), ' t_cross quantiles', trR.t_cross.quantile([0,.5,1]).values)
```