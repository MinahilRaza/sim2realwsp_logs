HYPOTHESIS: The target environment corrupts the handle_pos observation (and therefore handle_to_eef_pos) with a roughly +1 cm bias along world x plus per-step noise of about 3 mm per axis, so the policy steers toward a displaced, jittering handle estimate and misses or fumbles the grasp in some episodes.

The kinematic model reproduces the training handle_pos with an rms error of 0.02 mm and a maximum of 0.2 mm across all 50,000 training steps, so it is a reliable reconstruction of the true handle position from door_pos, hinge angle and handle angle. I will now apply it to the target rollouts, using each matched training episode's door yaw, and take the residual observed minus predicted as the sensor error at every step. From that I will get the mean bias in the world frame and in the door frame, its variation across episodes and across time, the noise standard deviation, and the lag-1 autocorrelation. A bias that is constant in the world frame with low per-episode spread would confirm a fixed sensor offset; a bias that rotates with the door yaw would instead indicate a physically moved handle or a door-frame calibration error.

```python
dpT = fld(O_tg, 'door_pos').astype(np.float64); hpT = fld(O_tg, 'handle_pos').astype(np.float64)
hiT = fld(O_tg, 'hinge_qpos')[..., 0].astype(np.float64); hqT = fld(O_tg, 'handle_qpos')[..., 0].astype(np.float64)
ang0_tg = ang0_tr[:20]
pred_tg = handle_model(PM, AX, dpT, hiT, hqT, ang0_tg)
res = hpT - pred_tg                                  # [20,500,3] sensor error (world frame)
print('overall mean error (world xyz):', res.mean((0, 1)), ' overall std:', res.std((0, 1)))
print('per-episode mean error:\n', res.mean(1))
print('std across episodes of per-episode mean:', res.mean(1).std(0))
print('per-episode within-episode std:\n', res.std(1).mean(0))
# over time
for a, b in [(0, 25), (25, 50), (50, 100), (100, 200), (200, 350), (350, 500)]:
    print(f'steps {a:3d}-{b:3d}: mean {res[:, a:b].mean((0, 1))}  std {res[:, a:b].std((0, 1))}')
# autocorrelation of noise
e = res - res.mean(1, keepdims=True)
for lag in (1, 2, 5):
    print('lag', lag, 'autocorr per axis', [(e[:, lag:, i] * e[:, :-lag, i]).mean() / (e[:, :, i] ** 2).mean() for i in range(3)])
# door-frame expression: rotate error by -(yaw) ; door yaw relative angle = ang0 - alpha
yaw = ang0_tg - PM[0]
Rinv = Rz(-yaw)
res_d = np.einsum('eij,etj->eti', Rinv, res)
print('door-frame per-episode mean error:\n', res_d.mean(1))
print('std across eps world:', res.mean(1).std(0), ' door-frame:', res_d.mean(1).std(0))
print('yaw range', yaw.min(), yaw.max())
print('corr of world y-bias with yaw:', np.corrcoef(yaw, res.mean(1)[:, 1])[0, 1], ' door-frame y-bias with yaw:', np.corrcoef(yaw, res_d.mean(1)[:, 1])[0, 1])
# distribution shape
from scipy import stats
print('kurtosis (0=gauss) per axis:', stats.kurtosis(e.reshape(-1, 3), axis=0), ' abs max', np.abs(e).max((0, 1)))
```