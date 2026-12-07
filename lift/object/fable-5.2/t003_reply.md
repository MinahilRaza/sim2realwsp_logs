HYPOTHESIS: The target environment changes the cube itself (the cube centre starts 3.5 mm higher, so the cube is probably larger or the surface it rests on is higher), which changes the grasp geometry and makes the hold less secure; the exact property is not confirmed yet.

The only observation difference at step 0 is cube z (and the matching gripper_to_cube z), which is +3.5 mm in the target with a small spread of 0.28 mm; joints, end effector and gripper are identical. The recorded actions match the policy's forward pass exactly, so there is no actuator-side discrepancy in what is recorded. A constant offset would mean a higher table or a sensor bias, while an offset that scales with cube size would mean a larger cube. I will now check whether the offset is proportional to cube half-size, what the resting cube height is after settling, whether gripper_to_cube stays consistent with cube_pos minus eef_pos, and how wide the fingers are when closed on the cube in each environment. Wider closed fingers in the target would confirm a larger cube; identical finger width with a constant z offset would point to a table or sensor change instead.

```python
# per-episode step-0 cube z and resting z
z0_tr, z0_tg = otr[:, 0, 2], otg[:, 0, 2]
# resting z: median over steps 20..40 (before the arm arrives)
zr_tr, zr_tg = np.median(otr[:, 20:40, 2], 1), np.median(otg[:, 20:40, 2], 1)
half_tr = zr_tr - 0.80
half_tg = zr_tg - 0.80
print('ep | z0_tr z0_tg d0 | rest_tr rest_tg drest | half_tr half_tg ratio')
for i in range(20):
    print('%2d | %.4f %.4f %+.4f | %.4f %.4f %+.4f | %.4f %.4f %.3f' % (i, z0_tr[i], z0_tg[i], z0_tg[i]-z0_tr[i], zr_tr[i], zr_tg[i], zr_tg[i]-zr_tr[i], half_tr[i], half_tg[i], half_tg[i]/half_tr[i]))
print('corr(d0, half_tr)=%.3f' % np.corrcoef(z0_tg - z0_tr, half_tr)[0, 1])
print('mean ratio half_tg/half_tr = %.4f  std %.4f' % ((half_tg/half_tr).mean(), (half_tg/half_tr).std()))
print('train all 100: resting half size range', (np.median(tr['obs'][:, 20:40, 2], 1) - 0.8).min(), (np.median(tr['obs'][:, 20:40, 2], 1) - 0.8).max())
print('target: resting half size range', half_tg.min(), half_tg.max())

# consistency: gripper_to_cube = cube_pos - eef_pos ?
for nm, o in [('train', tr['obs']), ('target', tg['obs'])]:
    r = o[..., 7:10] - (o[..., 0:3] - o[..., 45:48])
    r2 = o[..., 7:10] + (o[..., 0:3] - o[..., 45:48])
    print(nm, 'g2c - (cube - eef): mean', r.mean((0, 1)), 'maxabs', np.abs(r).max(), '| alt sign maxabs', np.abs(r2).max())

# gripper finger positions while holding (cube lifted)
for nm, o, s in [('train', tr['obs'], tr['is_success']), ('target', tg['obs'], tg['is_success'])]:
    m = s.astype(bool)
    q = o[..., 56:58][m]
    print(nm, 'gripper_qpos while lifted: mean', q.mean(0), 'std', q.std(0), ' opening (q0 - q1) mean %.5f' % (q[:, 0] - q[:, 1]).mean())
    print(nm, ' cube z while lifted mean %.4f, eef z %.4f, g2c z %.4f, |g2c| %.4f' % (o[..., 2][m].mean(), o[..., 47][m].mean(), o[..., 9][m].mean(), np.linalg.norm(o[..., 7:10][m], axis=1).mean()))
print('initial gripper qpos train', otr[:, 0, 56:58].mean(0), 'target', otg[:, 0, 56:58].mean(0))
```