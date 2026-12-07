HYPOTHESIS: The target environment reports (or places) the handle at a different position than in training — handle_pos and handle_to_eef_pos differ by up to 1.6 cm at t=0 while every other field is identical — so the policy reaches for the wrong spot and sometimes misses the handle.

The first run shows target success of 14/20 versus 18/20 on the same initial states in training, and returns drop from about 347 to 255. At step 0 the only fields that differ are handle_pos and handle_to_eef_pos, by the same amount, while door_pos, the arm state and everything else match exactly. I need to know what kind of difference this is: a constant offset in the world frame, a constant offset in the door frame (handle physically moved on the leaf), a per-step noise, or a scale error. I will examine the difference vector per episode and over time, express it in the door's rotated frame, and check whether handle_to_eef_pos still equals handle_pos minus eef_pos in the target data. A constant door-frame offset would point to a moved handle; a zero-mean per-step jitter would point to sensor noise.

```python
np.set_printoptions(precision=4, suppress=True, linewidth=160)
F = OBS_FIELDS
hp_tr, hp_tg = o_tr[:, :, F['handle_pos']], o_tg[:, :, F['handle_pos']]
dp_tr, dp_tg = o_tr[:, :, F['door_pos']], o_tg[:, :, F['door_pos']]
he_tr, he_tg = o_tr[:, :, F['handle_to_eef_pos']], o_tg[:, :, F['handle_to_eef_pos']]
ee_tr, ee_tg = o_tr[:, :, F['eef_pos']], o_tg[:, :, F['eef_pos']]

d0 = hp_tg[:, 0] - hp_tr[:, 0]
print('handle_pos diff (target - train) at t=0 per episode:')
print(d0)
print('norms', np.linalg.norm(d0, axis=1))

# consistency of handle_to_eef = handle_pos - eef_pos
print('\ntrain  max |he - (hp - ee)|', np.abs(he_tr - (hp_tr - ee_tr)).max())
print('target max |he - (hp - ee)|', np.abs(he_tg - (hp_tg - ee_tg)).max())
# door_to_eef consistency
de_tr, de_tg = o_tr[:, :, F['door_to_eef_pos']], o_tg[:, :, F['door_to_eef_pos']]
print('train  max |de - (dp - ee)|', np.abs(de_tr - (dp_tr - ee_tr)).max())
print('target max |de - (dp - ee)|', np.abs(de_tg - (dp_tg - ee_tg)).max())

# is handle_pos constant during early steps (door closed, handle not turned)?
print('\ntrain  handle_pos std over first 20 steps (mean over eps):', hp_tr[:, :20].std(axis=1).mean(axis=0))
print('target handle_pos std over first 20 steps (mean over eps):', hp_tg[:, :20].std(axis=1).mean(axis=0))
print('\ntarget ep0 handle_pos first 8 steps:\n', hp_tg[0, :8])
print('train  ep0 handle_pos first 8 steps:\n', hp_tr[0, :8])

# handle relative to door at t=0 in both
rel_tr = hp_tr[:, 0] - dp_tr[:, 0]
rel_tg = hp_tg[:, 0] - dp_tg[:, 0]
print('\nhandle - door at t=0, train:\n', rel_tr)
print('handle - door at t=0, target:\n', rel_tg)
print('norm train', np.linalg.norm(rel_tr, axis=1))
print('norm target', np.linalg.norm(rel_tg, axis=1))
```