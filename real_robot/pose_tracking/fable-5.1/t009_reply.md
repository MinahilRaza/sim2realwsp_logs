HYPOTHESIS: the real arm tracks the reference with a modestly larger lag (up to ~0.1 s) and tracking error (0.02–0.05 rad vs 0.005–0.015 rad in training), which the policy's near-goal fine control did not anticipate, causing it to never settle within 0.05 m with low speed

The tracking comparison shows real joints lag the reference by 0–6 steps (vs 1–2 in training) with 2–4x larger RMS error, especially on el1/wr0/wr1; this is a difference, but a modest one, so I need to see how the failures actually look. I now summarize each target rollout: the minimum distance reached, the time spent near the goal, the fingertip speed near the goal, whether the hold gate latched, and the final distance, and compare with the training rollouts of the same goals. Confirmation of a near-goal control problem would be rollouts that come close to the goal (< 0.05 m) but keep moving or drift; a different picture (e.g. never getting close, or a constant offset) would point to a kinematic/frame mismatch instead.

```python
lab = pd.read_csv('/data/rollout_labels.csv'); print(lab.head(3)); print(lab[lab.file.str.contains('target')].to_string())
print()
for e in range(20):
    df = logs[e]; L = tg['length'][e]
    dist = df['dist_tip_goal'].values[:L].astype(float)
    tipv = tg['obs'][e,:L,OBS_FIELDS['hist5_tip_vel']]; spd = np.linalg.norm(tipv,axis=1)
    near = dist<0.05
    hold = df['hold_held'].values[:L].astype(float)
    # final 1 s window
    w = slice(max(0,L-50), L)
    print(f"r{e} g{tg['goal_id'][e]} L={L} d0={dist[0]:.3f} dmin={dist.min():.3f}@{dist.argmin()} near_frac={near.mean():.2f} "
          f"final: d_mean={dist[w].mean():.3f} d_max={dist[w].max():.3f} spd_max={spd[w].max():.2f} spd_mean={spd[w].mean():.2f} hold_frac={np.nanmean(hold):.2f} "
          f"|a| max={np.abs(tg['actions'][e,:L,:6]).max():.2f}")
print("\nTraining rollouts 0-3 and some others")
for e in list(range(4))+[10,20,30]:
    L = tr['length'][e]
    err5 = tr['obs'][e,:L,OBS_FIELDS['hist5_err5']]; dist = np.linalg.norm(err5,axis=1)/5
    tipv = tr['obs'][e,:L,OBS_FIELDS['hist5_tip_vel']]; spd = np.linalg.norm(tipv,axis=1)
    w = slice(L-50, L)
    print(f"r{e} g{tr['goal_id'][e]} succ={tr['success'][e]} d0={dist[0]:.3f} dmin={dist.min():.3f}@{dist.argmin()} final d_mean={dist[w].mean():.3f} d_max={dist[w].max():.3f} spd_max={spd[w].max():.2f} hold_frac={np.nanmean(tr['hold_held'][e,:L]):.2f} first_near={tr['phase_first_step'][e]}")
```