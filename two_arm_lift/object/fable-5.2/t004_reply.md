HYPOTHESIS: The pot is larger in the target environment (body half-size 0.084 m instead of 0.07 m, so the pot centre rests 1.4 cm higher, the handles 2.8 cm higher at z = 0.958 and 1.4 cm farther out from the centre), and the policy, which never saw these height/offset combinations before lifting, mis-reads the situation and mis-places robot0's gripper relative to handle0.

The geometry measurement is exact and constant: in the pot frame the handles moved from (0, ±0.1549, 0.060) to (0, ±0.169, 0.074), and the resting pot centre from z = 0.870 to 0.884, which is consistent with a body grown from 14 cm to 16.8 cm with handles of unchanged size attached. So in the target the resting handle height (0.958) looks like a pot lifted 2.8 cm in training, while the pot centre looks lifted only 1.4 cm, a combination outside the training distribution. Now I need to see how this makes the policy fail: I will compare, for matched seeds, where each gripper ends up relative to its handle (the gripper-to-handle vector expressed in the pot's frame, plus world z), the end-effector heights, the gripper commands and the pot height over time, for target failures, target successes and training. If robot0 stalls at a consistent offset from handle0 (for example 2-3 cm too low or too short) in failures, that pins down which set point is wrong; I will also check the lift height reached in target successes against the 10 cm criterion, which is now measured from a lower pot bottom.

```python
def g2h_local(obs, which):
    R = quat_to_mat(obs[..., F['pot_quat']])
    g = obs[..., F[f'gripper{which}_to_handle{which}']]
    return np.einsum('...ji,...j->...i', R, g)   # in pot frame

succ_tg = tg['success'].astype(bool)
ph_tg, ph_tr = tg['phases'], tr['phases']

def summarize(name, obs, act, sel, steps=(10, 20, 30, 40, 60, 100, 200, 400, 499)):
    print(f'--- {name} (n={len(sel)})')
    g0 = g2h_local(obs[sel], 0); g1 = g2h_local(obs[sel], 1)
    d0 = np.linalg.norm(obs[sel][..., F['gripper0_to_handle0']], axis=-1)
    d1 = np.linalg.norm(obs[sel][..., F['gripper1_to_handle1']], axis=-1)
    for t in steps:
        print(f' t={t:3d} g2h0_local {np.median(g0[:, t], 0)} |d0| {np.median(d0[:, t]):.3f}  g2h1_local {np.median(g1[:, t], 0)} |d1| {np.median(d1[:, t]):.3f}'
              f'  potz {np.median(obs[sel][:, t, 2]):.3f} eef0z {np.median(obs[sel][:, t, 56]):.3f} eef1z {np.median(obs[sel][:, t, 106]):.3f}'
              f'  grip0 {np.median(act[sel][:, t, 7]):+.2f} grip1 {np.median(act[sel][:, t, 15]):+.2f}')

fail_i = np.where(~succ_tg)[0]; succ_i = np.where(succ_tg)[0]
summarize('TARGET failures', obs_tg, act_tg, fail_i)
summarize('TARGET successes', obs_tg, act_tg, succ_i)
summarize('TRAIN matched to target failures', obs_tr, act_tr, np.array(idx)[fail_i])
summarize('TRAIN all', obs_tr, act_tr, np.arange(100))

# per-episode: robot0 offset to handle0 at step 40 and min distance over episode
print('\nper target episode: seed, succ, min|d0|, min|d1|, g2h0_local at t=40, g2h1_local at t=40, max pot bottom height')
for i in range(20):
    d0 = np.linalg.norm(obs_tg[i][:, F['gripper0_to_handle0']], axis=-1)
    d1 = np.linalg.norm(obs_tg[i][:, F['gripper1_to_handle1']], axis=-1)
    print(seeds_tg[i], int(succ_tg[i]), f'{d0.min():.3f} {d1.min():.3f}', g2h_local(obs_tg[i, 40], 0), g2h_local(obs_tg[i, 40], 1),
          f'{(obs_tg[i, :, 2] - 0.084 - 0.80).max():.3f}', f'final {(obs_tg[i, -1, 2] - 0.884):.3f}')
```