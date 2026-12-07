HYPOTHESIS: the target environment perturbs only the observed pot position (constant +0.99 cm world-x bias plus 3 mm white noise, propagated to the handle and gripper-to-handle fields); the bias makes robot0 chase an apparent lateral error whose learned response is coupled into forward/upward motion and a weaker close command, so robot0 stops too high and misses or only marginally grasps the bar.

Fix A is saved (b0 only, copy in /work/best_1). At the grasp decision the residual noise flips the gripper sign in only 1.6–1.8% of states and jitters robot0's commanded motion by ~1 mm/step against typical commands of 20–30 mm/step, so no further noise-specific edit is justified. To make sure the compensation value is not tuned to a few episodes, I now re-estimate the bias on a longer static window (steps 0–24, 500 samples) and test whether it depends on the pot's yaw or table position (it should not, if it is a fixed world-frame sensor offset); a dependence would call for a different parametrisation of the correction.

```python
T=25
rows=[]
for k,s in enumerate(seeds):
    d = tg['obs'][k][:T,0:3]-tr['obs'][s][:T,0:3]
    rows.append(dict(seed=s, yaw=np.degrees(yaw_from_quat(tr['obs'][s][0,3:7])), px=tr['obs'][s][0,0], py=tr['obs'][s][0,1], dx=d[:,0].mean(), dy=d[:,1].mean(), dz=d[:,2].mean(), sx=d[:,0].std()))
bd=pd.DataFrame(rows)
print(bd.round(4).to_string())
allD=np.concatenate([tg['obs'][k][:T,0:3]-tr['obs'][s][:T,0:3] for k,s in enumerate(seeds)])
print('bias estimate (500 samples): mean', allD.mean(0).round(5), ' s.e.', (allD.std(0)/np.sqrt(len(allD))).round(5), ' noise std', allD.std(0).round(5))
print('corr(dx, cos yaw) %.2f  corr(dx, sin yaw) %.2f  corr(dx, px) %.2f  corr(dx, py) %.2f' % (np.corrcoef(bd.dx,np.cos(np.radians(bd.yaw)))[0,1], np.corrcoef(bd.dx,np.sin(np.radians(bd.yaw)))[0,1], np.corrcoef(bd.dx,bd.px)[0,1], np.corrcoef(bd.dx,bd.py)[0,1]))
print('spread of per-episode dx: std %.5f, expected from noise alone %.5f' % (bd.dx.std(), allD[:,0].std()/np.sqrt(T)))
# check pre-contact assumption: does the pot stay static until T=25 in training for these seeds?
print('train pot_pos max movement by step 25:', max(np.abs(tr['obs'][s][:T,0:3]-tr['obs'][s][0,0:3]).max() for s in seeds))
```