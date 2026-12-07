HYPOTHESIS: The target environment differs from training only in its pot-position sensor. It reports pot_pos (and the derived handle positions and gripper-to-handle vectors) with a constant bias of (+0.0099 ± 0.00014, -0.0001, -0.0001) m plus Gaussian white noise σ≈2.86 mm per axis. The policy servos its grippers onto this biased signal, ending about 0.8 cm off in true x at closure, which causes missed and insecure grasps.

The bias is now pinned down from 438 static-pot samples: x = +9.91 mm ± 0.14, y and z within 1 s.e. of zero. The noise is Gaussian (normality p = 0.86, kurtosis ≈ 0). The windowed reward-model fit gives the same x bias (0.008-0.010 m) in every 100-step window, so it is constant throughout the episode, not a drift. Some pot-derived normalised input does reach the ±10 clip, but only 5e-5 of all inputs are clipped anywhere, so a bias-cancelling bias edit in the first layer is exact in practically every state. I will first record the findings in /work/notes.md. Then I will check which inputs ever clip and quantify how the clip would limit an exact b0 correction. If those clipped states are only after the pot has fallen or far-away arm states, the correction b0' = b0 - W0[:, x-columns]·(0.0099/sd) is exactly equivalent to feeding the network bias-free observations.

```python
notes = """# Notes: TwoArmLift target-env diagnosis

## Findings (runs 1-17)
- Policy forward pass reproduces recorded actions exactly (err 3e-8).
- Matched seeds differ already at step 0 ONLY in pot-derived fields (pot_pos, handle0/1_xpos, gripper0/1_to_handle0/1), all by the SAME 3-vector.
- Target pot-position SENSOR corruption: obs = true + b + n, b = (+0.0099 +-0.00014, -0.0001, -0.0001) m, n ~ N(0, 2.86 mm) per axis, white (lag1 ~ -0.05), Gaussian, independent axes, common to all 15 pot-derived inputs. Quaternion, joints, eef, gripper uncorrupted.
- Reward model reproduces train rewards exactly; on target best fit with bias x=+0.01 (err 0.0026 vs 0.0051 for no bias) -> pot physically where it is in training; sensor is biased. Windowed fits: bias constant over the episode.
- Arm/gripper dynamics identical (regressions of qdot_{t+1} on action & qdot match per joint; finger response identical).
- Mechanism: during approach the policy servos the OBSERVED gripper-handle vector to its trained set point -> TRUE vector off by -0.85 cm (robot0) / -0.64 cm (robot1) in x by t=30-35 (+ -0.5 cm z robot0). Seeds 37/43/5: robot0 never closes (gripper stays ~2 cm high/off). Seed 12: pot slips out of robot0 hand during lift.
- Bias effect on actions (same state): mean shift up to 0.08-0.09 (a[10], a[12]); noise: zero-mean rms 0.02-0.06; noise integrates as sqrt(N) -> minor.
- Target failures also failing in train: 11, 30, 33, 36. Target-specific failures: 5, 7, 12, 28, 37, 43.
"""
os.makedirs('/work', exist_ok=True)
open('/work/notes.md','w').write(notes)
Xall = np.concatenate([tr['obs'].reshape(-1,119), tg['obs'].reshape(-1,119)])
Xn = normalize(Xall)
clipped = np.abs(Xn) >= NORM['clip_obs']-1e-6
cols = np.where(clipped.any(0))[0]
names_by_col = {}
for n_, sl in OBS_FIELDS.items():
    for c in range(sl.start, sl.stop): names_by_col[c]=n_
for c in cols: print(c, names_by_col[c], 'n clipped', clipped[:,c].sum())
# for pot cols: when clipped, what is the state?
for c in [c for c in cols if c in POSC]:
    rows_ = np.where(clipped[:,c])[0]
    print('col',c,'example raw values', Xall[rows_[:5],c].round(3), 'mean', NORM['obs_mean'][c].round(3), 'sd', sd[c].round(4))
```