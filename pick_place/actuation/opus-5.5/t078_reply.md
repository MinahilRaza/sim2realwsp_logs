HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel "keep open while moving" cue and turns its gripper hover loop into a delayed relay oscillation that closes the fingers above the carton. The saved edit (joint_vel ×1.4 + 0.1 s finger-position predictor) compensates without disturbing later phases.

The carry probe reproduces the recorded release timing closely (orig release steps within 0–3 steps of recorded in 9/12 episodes). Its x at the release command is systematically larger than the recorded x at contact loss, because the hand keeps moving while the fingers open, so only orig-vs-edit comparisons are meaningful. Under best_1, release x is essentially unchanged (mean change −0.007 m; same 4/12 count inside the strict range at command time). The release comes about 5–15 steps later, at larger y (mean ≈ 0.12 vs 0.08). That is closer to the compartment centre (y = 0.158), so carry is not harmed. The last phase to check is after release, where the edit adds 2.8% "→ close" commands in target. A re-close near the placed carton would ruin the success condition (grip site must be > 4.2 cm away at the end). I will check where those extra close commands occur, measured by distance from grip site to carton, and whether they form sustained runs. Isolated single-step closes far from the carton are harmless; runs of ≥3 close steps within ~6 cm of the carton would be a risk.

```python
def after_release_check(Wd, obs, L, n):
    res_ = []
    for e in range(n):
        m = np.where(L[e] == 4)[0]
        if len(m) == 0: continue
        a0 = policy_act(W, obs[e, m])[:, 7]; a1 = policy_act(Wd, obs[e, m])[:, 7]
        d_ = np.linalg.norm(obs[e, m, 49:52] - obs[e, m, 7:10], axis=1) * 100
        flips = (a0 <= 0) & (a1 > 0)
        # longest run of a1>0 within 6 cm vs a0
        def longest(mask):
            best = cur = 0
            for v in mask:
                cur = cur + 1 if v else 0; best = max(best, cur)
            return best
        res_.append([e, len(m), flips.sum(), (flips & (d_ < 6)).sum(), longest((a0 > 0) & (d_ < 6)), longest((a1 > 0) & (d_ < 6)),
                     d_[flips].min() if flips.any() else np.nan])
    return np.array(res_)
ar_tg = after_release_check(QP_final, obs_tg, Lg, 20); ar_tr = after_release_check(QP_final, obs_tr, Lr, 100)
print('cols: ep, n after-release steps, flips->close, flips within 6cm, longest close-run<6cm orig, edit, min dist of flips (cm)')
print('target:\n', np.round(ar_tg, 1))
print('train summary: eps %d, total flips %d, flips<6cm %d, eps where edit longest run<6cm >= 3: %d (orig %d)' % (
    len(ar_tr), ar_tr[:, 2].sum(), ar_tr[:, 3].sum(), (ar_tr[:, 5] >= 3).sum(), (ar_tr[:, 4] >= 3).sum()))
```