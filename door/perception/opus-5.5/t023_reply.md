HYPOTHESIS: The constant +1 cm world-x offset of the target's handle_pos sensor is the main cause of failure: it moves the gripper's x clearance at the handle from about 0.023 to about 0.012 m, into the collision/stall region. Fix A (layer-0 re-calibration) removes it.

The last run failed only because `off_tr` had been overwritten by a loop variable in run 13 (it held one episode's 500 time steps, not the 100 initial offsets). I'll recompute the initial handle−door offset from `th_all` and the initial door positions and rerun the same analysis. The analysis checks whether the 6 training failures are low-clearance episodes, what drives low clearance (door rotation or placement), and whether success stays at 100% at the top of the clearance range. If the failures cluster at low clearance and success holds up to about 0.035, the clean policy's set point is near the low edge of a safe band. If not, I'll keep the pure calibration.

```python
off_init_tr = th_all - o_tr[:,0,0:3]
trR=R[R.env=='tr'].copy().reset_index(drop=True)
trR['rot']=np.arctan2(off_init_tr[:,1],off_init_tr[:,0]); trR['door_x']=o_tr[:,0,0]; trR['door_y']=o_tr[:,0,1]
print(trR[trR.succ==0][['ep','x_cross','z_cross','t_cross','hqmax','grip_after','rot']].round(3).to_string())
print('success rate by x_cross (train):')
print(trR.groupby(pd.cut(trR.x_cross,[-0.05,0.012,0.015,0.017,0.019,0.021,0.025,0.03,0.035,0.05]),observed=True).succ.agg(['size','mean']).round(2).T.to_string())
xc=trR.x_cross.fillna(trR.x_cross.median())
print('corr x_cross with rot %.2f, door_x %.2f, door_y %.2f, z_cross %.2f'%tuple(np.corrcoef(xc,trR[c].fillna(0))[0,1] for c in ['rot','door_x','door_y','z_cross']))
print('max train x_cross', trR.x_cross.max().round(3), ' t_cross quantiles', trR.t_cross.quantile([0,.5,1]).values)
```