HYPOTHESIS: The target environment reports the pot (and hence handle and gripper-to-handle) position with an error, roughly +1 cm in x plus some per-episode scatter, even though the handle geometry is unchanged; robot0 then closes at a slightly wrong place and misses its handle. This is still to be verified against a real physical displacement of the pot.

Run 3 showed that the handle offsets in the pot frame are identical in both environments (0.155 m, 0.06 m up), so the pot's shape is unchanged. But at t=0 the target pot_pos differs from the matched training value by +0.005 to +0.016 m in x, a few mm in y, and up to ±8 mm in z, with pot z values as low as 0.862 (below the resting height 0.870), which is not physically possible for a pot resting on the table. That suggests an observation error rather than a real displacement. Next I check how this difference evolves over time while the pot is still untouched (steps 0-15): a constant offset per episode means a sensor bias, per-step variation means noise, and a decaying transient means a real physical settle. I will also check whether the reported pot z is consistent with the lift/success phase flags (which come from the true state), which separates sensing error from real motion.

```python
np.set_printoptions(suppress=True, linewidth=200)
pp_tg = obs_tg[:, :, sl('pot_pos')].astype(np.float64)
pp_tr = obs_tr[:, :, sl('pot_pos')].astype(np.float64)

# time evolution in the untouched period for a few target episodes
for e in (0, 3, 6, 13):
    print(f'target ep {e} seed {tg_seed[e]} pot_pos t=0..11:')
    print(np.round(pp_tg[e, :12], 4).T)
    print(f'train matched pot_pos t=0..11:')
    print(np.round(pp_tr[jm[e], :12], 4).T)

# per-step change of pot_pos in first 10 steps
print('target: std over t=0..9 of pot_pos per ep (x,y,z):\n', np.round(pp_tg[:, :10].std(1), 5)[:8])
print('train : std over t=0..9 of pot_pos per ep (x,y,z):\n', np.round(pp_tr[jm][:, :10].std(1), 5)[:8])

# step-to-step differences statistics (whole episode) -> noise level?
for name, pp in (('train', pp_tr[jm]), ('target', pp_tg)):
    dd = np.diff(pp[:, :10], axis=1)
    print(name, 'mean |step diff| t<10 (x,y,z):', np.round(np.abs(dd).mean((0, 1)), 5))

# consistency between reported pot z and lift/success flags
ph_tg = tg['phases']; ph_tr = tr['phases']
li = phase_names.index('lift'); si = phase_names.index('success')
for name, pp, ph in (('train', pp_tr, ph_tr), ('target', pp_tg, ph_tg)):
    z = pp[:, 1:, 2]            # obs before action t+1 = state after step t
    lift = ph[:, :-1, li]; suc = ph[:, :-1, si]
    print(f'{name}: pot z when lift flag off: max {z[~lift].max():.4f}; when lift on: min {z[lift].min():.4f};'
          f' success on: min {z[suc].min():.4f}; success off: max {z[~suc].max():.4f}')
```