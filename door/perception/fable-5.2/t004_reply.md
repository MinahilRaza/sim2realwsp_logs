HYPOTHESIS: The target environment corrupts the handle_pos observation (and therefore handle_to_eef_pos) with a roughly +1 cm bias along world x plus per-step noise of about 3 mm per axis, so the policy steers toward a displaced, jittering handle estimate and misses or fumbles the grasp in some episodes.

Run 3 shows the handle site is not rigidly attached to the door leaf: it moves by up to 5.6 cm when the handle turns with the hinge closed, and its height drops as far as -0.15 m, so the lever tip swings about the latch axis. A simple "rotate by hinge angle" model therefore leaves a 0.036 rad residual and is not good enough. I will fit a proper kinematic model on the clean training data: handle site = door_pos + Rz(yaw + hinge) (p_latch + R_axis(k q) s), with the latch pivot, the lever arm and the per-episode yaw taken from the t=0 geometry. This is a model of the data, not of the policy weights, so scipy least squares is permitted here. If the fit residual on training is at sub-millimetre level, I can subtract the predicted true handle position from the target observations at every step and get the bias and noise through the entire episode.

```python
from scipy.optimize import least_squares
def Rz(a):
    c, s = np.cos(a), np.sin(a); z = np.zeros_like(a); o = np.ones_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)
def Raxis(axis, a):
    c, s = np.cos(a), np.sin(a); z = np.zeros_like(a); o = np.ones_like(a)
    if axis == 0: return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)
    if axis == 1: return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)
    return Rz(a)

def handle_model(params, axis, door_pos, hinge, hq, ang0):
    alpha, sx, sy, sz, k, kh = params
    r0 = 0.1118034
    c0 = np.array([r0 * np.cos(alpha), r0 * np.sin(alpha), -0.025])
    s = np.array([sx, sy, sz])
    local = (c0 - s) + np.einsum('...ij,j->...i', Raxis(axis, k * hq), s)
    R = Rz(ang0[:, None] - alpha + kh * hinge)
    return door_pos + np.einsum('...ij,...j->...i', R, local)

dp = fld(O_tr, 'door_pos').astype(np.float64); hpo = fld(O_tr, 'handle_pos').astype(np.float64)
hi = fld(O_tr, 'hinge_qpos')[..., 0].astype(np.float64); hqq = fld(O_tr, 'handle_qpos')[..., 0].astype(np.float64)
rel0 = hpo[:, 0] - dp[:, 0]; ang0_tr = np.arctan2(rel0[:, 1], rel0[:, 0])
print('rel0 xy norm', np.linalg.norm(rel0[:, :2], axis=1).min(), np.linalg.norm(rel0[:, :2], axis=1).max(), 'z', rel0[:, 2].min(), rel0[:, 2].max())
best = None
for axis in (0, 1):
    for k0 in (1.0, -1.0):
        for a0 in (0.0, 1.5, 3.0, -1.5):
            f = lambda p: (handle_model(p, axis, dp, hi, hqq, ang0_tr) - hpo)[:, ::5].ravel()
            res = least_squares(f, [a0, 0.1, 0.0, 0.0, k0, 1.0])
            rms = np.sqrt(np.mean(res.fun ** 2))
            if best is None or rms < best[0]: best = (rms, axis, res.x)
    print('axis', axis, 'best so far rms', best[0], best[2].round(4))
rms, AX, PM = best
pred_tr = handle_model(PM, AX, dp, hi, hqq, ang0_tr)
print('train full residual: rms', np.sqrt(np.mean((pred_tr - hpo) ** 2)), 'max', np.abs(pred_tr - hpo).max())
```