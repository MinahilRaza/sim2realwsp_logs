HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls (pressing harder than it would in training, because its shoulder command also depends on absolute height); at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 78 raises a concern about B rather than A. When one arm grasps alone with the pot on the table, the training policy barely pulls (intended upward motion +2.4 mm/step for robot1, +8.0 for robot0), and the original policy in the target is similar (+5.4 and +13.3). With B, robot1 pulls at +12.1 and with the final weights at +13.7, close to what it uses in a real two-arm lift (+14.8 in training). The delay term adds only about 0.2 to this; almost all of it is B. If that pull is enough to tip the pot about its far bottom edge before the second arm has grasped, B would create a new failure mode. I can test this empirically, because the recorded rollouts contain lone-grasp states with a wide range of pull strengths. This run bins those states (both environments, original policy) by the grasping arm's intended upward motion and measures what the pot actually did over the next 10 steps: change in tilt and rise of the grasped handle. If tilt stays small up to about 15 mm/step, the stronger lone pull under B is harmless. If tilt grows clearly beyond some level below 14, I need to reduce B's strength or accept a smaller hold raise.

```python
def lone_response(lab, obs, phases, b, horizon=10):
    hgt = obs[:, :, 2] - b - 0.8; g0 = phases[:, :, 2].astype(bool); g1 = phases[:, :, 3].astype(bool)
    Rm = quat_to_mat(obs[..., 3:7].astype(float)); tilt = np.degrees(np.arccos(np.clip(Rm[..., 2, 2], -1, 1)))
    out = {}
    for r, m_all in ((0, g0 & ~g1 & (hgt < 0.02)), (1, g1 & ~g0 & (hgt < 0.02))):
        rows = []
        for e_ in range(obs.shape[0]):
            ts = np.where(m_all[e_, :500 - horizon])[0]
            if len(ts) == 0: continue
            X = obs[e_, ts]; iz = intended(W_orig, X)[r][..., 2] * 1000
            # mean intended over the horizon window (recorded actions follow the original policy)
            for k, t in enumerate(ts):
                if not m_all[e_, t:t + horizon].all(): continue
                izw = np.mean(intended(W_orig, obs[e_, t:t + horizon])[r][..., 2]) * 1000
                rows.append((izw, tilt[e_, t + horizon] - tilt[e_, t], (obs[e_, t + horizon, 9 + 3*r] - obs[e_, t, 9 + 3*r]) * 1000, tilt[e_, t]))
        out[r] = np.array(rows)
        if len(rows) == 0: continue
        A_ = out[r]; print(f'{lab} robot{r} grasping alone, n windows {len(A_)}: mean intended dz over 10 steps -> change in tilt (deg) and own-handle height (mm) over those 10 steps')
        for lo_, hi_ in ((-50, 0), (0, 5), (5, 10), (10, 15), (15, 20), (20, 60)):
            m_ = (A_[:, 0] >= lo_) & (A_[:, 0] < hi_)
            if m_.sum() < 5: continue
            print(f'     intended [{lo_:+d},{hi_:+d}) n={m_.sum():4d}: d tilt median {np.median(A_[m_, 1]):+.2f} p90 {np.percentile(A_[m_, 1], 90):+.2f} | d handle z median {np.median(A_[m_, 2]):+.1f} p90 {np.percentile(A_[m_, 2], 90):+.1f} | tilt at start median {np.median(A_[m_, 3]):.1f}')
    return out
LR_tr = lone_response('TRAIN ', obs_tr, tr['phases'], 0.07)
LR_tg = lone_response('TARGET', obs_tg, tg['phases'], 0.084)
# distribution of the lone-arm intended dz under each weight set in the target lone-grasp states
hgt_t = obs_tg[:, :, 2] - 0.084 - 0.8
for r, m_ in ((0, g_tg[:, :, 0] & ~g_tg[:, :, 1] & (hgt_t < 0.02)), (1, g_tg[:, :, 1] & ~g_tg[:, :, 0] & (hgt_t < 0.02))):
    X = obs_tg[m_]
    if len(X) < 5: continue
    for nm, Wx in WL:
        iz = intended(Wx, X)[r][..., 2] * 1000; print(f'TARGET robot{r} lone-grasp states (n={len(X)}) {nm:5s}: intended dz pct 10/25/50/75/90 {np.round(np.percentile(iz, [10, 25, 50, 75, 90]), 1)}; share > 15: {np.mean(iz > 15):.2f}, > 20: {np.mean(iz > 20):.2f}')
```