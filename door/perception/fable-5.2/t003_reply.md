HYPOTHESIS: The target environment corrupts the handle_pos observation (and therefore handle_to_eef_pos) with a roughly +1 cm bias along world x plus per-step noise of about 3 mm per axis, so the policy steers toward a displaced, jittering handle estimate and misses or fumbles the grasp in some episodes.

Run 2 shows handle_pos is perfectly constant over the first steps in training but jitters with std about 3 mm per axis in the target, and its mean is shifted by about +1 cm in x. The identity handle_to_eef_pos = handle_pos - eef_pos still holds, so the corruption enters handle_pos and propagates. Next I will build a geometric model of the true handle position from door_pos, hinge angle and door yaw using the clean training data, then apply it to the target to separate the residual into bias and noise over the whole episode. I want to know whether the bias is constant in the world frame or the door frame, whether the noise is white or correlated in time, and whether any other field (door_pos, eef_pos, joints) is also corrupted. I will also check whether the handle itself is physically in the same place, by seeing whether the model built from training predicts where the gripper is when the handle turns.

```python
# 1) geometric model of handle_pos from door_pos, hinge, yaw, handle_qpos using TRAIN data (clean)
O_tr, O_tg = tr['obs'], tg['obs']
def fld(O, name): return O[..., F[name]]
rel = fld(O_tr, 'handle_pos') - fld(O_tr, 'door_pos')      # [100,500,3]
hinge = fld(O_tr, 'hinge_qpos')[..., 0]
hq = fld(O_tr, 'handle_qpos')[..., 0]
ang = np.arctan2(rel[..., 1], rel[..., 0])
yaw0 = ang[:, 0]                                           # per-episode reference angle at t=0
print('rel xy norm: min/max', np.linalg.norm(rel[..., :2], axis=-1).min(), np.linalg.norm(rel[..., :2], axis=-1).max())
print('rel z: min/max', rel[..., 2].min(), rel[..., 2].max())
# does rel angle change = hinge angle (sign?)
dang = ang - yaw0[:, None]
m = np.abs(hinge) > 0.02
print('slope of d(angle) vs hinge:', np.polyfit(hinge[m], dang[m], 1))
print('resid std after hinge fit:', (dang[m] - np.polyval(np.polyfit(hinge[m], dang[m], 1), hinge[m])).std())
# does handle rotation move the handle site?
m2 = (np.abs(hinge) < 1e-3) & (np.abs(hq) > 0.3)
print('with hinge~0 and handle turned: max |rel - rel0|', np.abs(rel[m2] - np.repeat(rel[:, :1], 500, 1)[m2]).max() if m2.any() else None)
print('handle_qpos range train', hq.min(), hq.max(), 'target', fld(O_tg,'handle_qpos').min(), fld(O_tg,'handle_qpos').max())
print('hinge range train', hinge.min(), hinge.max(), 'target', fld(O_tg,'hinge_qpos').min(), fld(O_tg,'hinge_qpos').max())
```