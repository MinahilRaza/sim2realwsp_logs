HYPOTHESIS: The target environment corrupts only the cube-position observation: about +1 cm bias in x plus ~3 mm per-step noise, applied to cube_pos and hence to gripper_to_cube_pos. The physics and rewards use the true cube position.

Run 7 confirmed the reward formula exactly in training: 93% of non-lifted steps match the no-grasp formula and the rest match the grasp formula, with median error 1e-8, using the observed next-step g2c. In the target only 5% match and the median error is 0.010. So the reward, computed from the true state, disagrees with the observed g2c: the observation is corrupted, not the cube's real placement. Now I'll estimate the corruption precisely. I'll invert the reward on approach steps where the gripper is clearly not grasping (true distance > 3 cm) to get d_true, then fit a constant offset b with |obs_g2c − b| ≈ d_true (a data model, not weights). I'll also check the residual scatter and whether b differs between early and late steps. A b close to (+0.010, 0, 0) with residual scatter of ~3 mm would confirm a fixed sensor bias plus white noise; time-dependence would point to drift.

```python
o=tg['obs']; r=tg['rewards']; iss=tg['is_success'].astype(bool)
m = ~iss[:,:-1]
dtrue_all = true_d_from_reward(r[:,:-1])          # assuming no grasp
obsg = o[:,1:,g2c]
sel = m & (dtrue_all>0.03) & (dtrue_all<0.25)
X = obsg[sel]; y = dtrue_all[sel]
tt = np.broadcast_to(np.arange(499),m.shape)[sel]
def resid(b, X=X, y=y): return np.linalg.norm(X-b,axis=1)-y
fit = least_squares(resid, np.zeros(3)); print('n',sel.sum(),'bias fit',fit.x.round(4),'resid std',resid(fit.x).std().round(4), 'resid with b=0 std', resid(np.zeros(3)).std().round(4))
for lo,hi in [(0,40),(40,80),(80,500)]:
    s=(tt>=lo)&(tt<hi)
    if s.sum()>20:
        f=least_squares(lambda b: resid(b,X[s],y[s]), np.zeros(3)); print(f't in [{lo},{hi}) n={s.sum()} b={f.x.round(4)}')
# same for training as a sanity check (should be ~0)
o2=tr['obs']; r2=tr['rewards']; iss2=tr['is_success'].astype(bool)
dt2=true_d_from_reward(r2[:,:-1]); s2=(~iss2[:,:-1])&(dt2>0.03)&(dt2<0.25)
f2=least_squares(lambda b: np.linalg.norm(o2[:,1:,g2c][s2]-b,axis=1)-dt2[s2], np.zeros(3)); print('train bias fit', f2.x.round(5))
```