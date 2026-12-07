HYPOTHESIS: Carton-position sensor corruption. The target adds a constant bias of about (+0.015, +0.015, 0) m plus about 3 mm white noise to the carton position, and both milk_pos and milk_to_eef_pos inherit it, the latter rotated into the gripper frame. The policy therefore perceives the carton about 2 cm from where it is.

The gripper-frame m2e error is well explained by R_t^T·err_t: the fitted linear map is close to the actual R^T, with diagonal ≈ (0.85, −1.04, −0.92). A residual of about 3 mm in x and y remains, so either m2e has some independent noise or I have the computation slightly wrong. To build a faithful corruption model for offline tests, I will compare several generative formulas for target m2e: lagged vs unlagged rotation and eef, corrupted milk_pos from step t vs t−1. The formula with near-zero residual is the model. I will also measure how much the gripper orientation (yaw) varies in training episodes. That decides whether a constant gripper-frame correction of m2e can be accurate, or whether the m2e bias depends on orientation.

```python
def m2e_models(o):
    t = np.arange(1, 500)
    Rm1 = Rot.from_quat(o[t-1,52:56]); Rt = Rot.from_quat(o[t,52:56])
    out = {}
    out['lag_all_obs(t-1)'] = Rm1.inv().apply(o[t-1,7:10]-o[t-1,49:52])
    out['R(t-1), milk_obs(t), eef(t-1)'] = Rm1.inv().apply(o[t,7:10]-o[t-1,49:52])
    out['R(t), milk_obs(t), eef(t)'] = Rt.inv().apply(o[t,7:10]-o[t,49:52])
    out['R(t-1), milk(t), eef(t)'] = Rm1.inv().apply(o[t,7:10]-o[t,49:52])
    return {k: np.abs(v - o[t,0:3]).mean(0) for k,v in out.items()}
for name, O in [('train', tro[:3]), ('target', tgo[:3])]:
    for e in range(3):
        print(name, e, {k: v.round(4) for k,v in m2e_models(O[e]).items()})
# independent-noise model: m2e_obs[t] = R(t-1)^T(true_milk(t-1)-eef(t-1)) + R^T(bias) + noise2 ?  -> look at residual after removing R_t^T err_t
res = M - P1
print('residual (m2e err - R_t^T err_t) mean', res.mean(0), 'std', res.std(0))
# gripper yaw variation in training
yaws=[]
for e in range(100):
    q = tr['obs'][e,:,52:56]; eul = Rot.from_quat(q).as_euler('xyz')
    yaws.append(eul[:,2])
yaws=np.array(yaws)
print('train eef yaw (deg): overall range', np.degrees(yaws.min()).round(1), np.degrees(yaws.max()).round(1), 'per-episode std mean', np.degrees(yaws.std(1)).mean().round(1))
print('yaw percentiles', np.degrees(np.percentile(yaws,[1,10,50,90,99])).round(1))
eul_all = Rot.from_quat(tr['obs'][:,:,52:56].reshape(-1,4)).as_euler('xyz'); print('roll/pitch pct', np.degrees(np.percentile(eul_all[:,0],[1,50,99])).round(1), np.degrees(np.percentile(eul_all[:,1],[1,50,99])).round(1))
```