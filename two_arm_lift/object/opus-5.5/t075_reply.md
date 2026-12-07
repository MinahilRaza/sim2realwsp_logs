HYPOTHESIS: The target pot is ~20% larger and heavier (bar/rim/wall 2.8 cm higher, 1.4 cm further out relative to the robots). On its descend-and-retract approach, the policy's inner finger must pass over the pot wall with the fingertip above the rim. Starting ~2.7 cm lower relative to the rim, the shoulder-driven path (retract:descent ≈ 0.85) is borderline, so the finger often lands on the rim and wedges; the proprioceptive hold set-point leaves the bottom marginal.

Run 74 gives a data-calibrated wedge predictor. The minimum grip-site height while the eef is 5-6.5 cm short of the bar (inner finger over the wall) has AUC 0.74: the wedge rate is 0.29 below 2.5-3 cm and 0.07-0.09 above. Trajectories that never enter that zone wedge 2% of the time. The old crossing metric is similarly predictive (AUC 0.74), but its thresholds are much looser than I assumed: crossing at < −2 cm gives only 20% wedges. My earlier "clean" metric was far too strict, which may have undervalued the shoulder-gain fix.

I will re-rank the simple candidates with the calibrated metric: P(wedge) predicted from wall_minup using the empirical rates (0.02 if the zone is never entered, 0.29 if < 2.5 cm, 0.09 otherwise). Candidates are shoulder row scaling s ∈ {1, 0.5, 0.33, 0.2}, with and without the translation, in both environments. I also check the hold side effect: the change in commanded upward motion on recorded target hold states, converted into an equilibrium height shift with the measured scene restoring gain (~0.25-0.3).

```python
def wedge_prob(TR, r):
    f = traj_features(TR, r, T=TR.shape[1]); w = f['wall_minup']
    p = np.where(np.isnan(w), 0.02, np.where(w < 0.025, 0.29, 0.09))
    return p, w
def summarize4(name, TR):
    s = f"{name:26s}"; pb = np.ones(len(TR))
    for r in (0,1):
        p, w = wedge_prob(TR, r); pb *= (1-p)
        cl, co, re, tz = clean_metric(TR, r)
        s += f"| r{r} P(wedge) {p.mean():.3f} wall<2.5 {np.mean(w<0.025):.2f} zone {re.mean():.2f} @t{int(np.median(tz[tz>=0])) if (tz>=0).any() else -1} "
    print(s + f"| P(no wedge both) {pb.mean():.3f}")
for s_ in [1.0, 0.5, 0.33, 0.2]:
    Ws = W_scale_rows(Wo, [1, 9], s_)
    for pnm, pf in [('', None), ('+transl', perceive_ideal)]:
        for gnm, O0 in [('TGT', O0_tg), ('TRAIN', O0_tr)]:
            TR, AC = surrogate_t(Ws, O0, T=61, perceive=pf)
            summarize4(f"s={s_}{pnm} {gnm}", TR)
        dv = vz_both(Ws, pf(Oh_tg) if pf else Oh_tg) - vz_both(Wo, Oh_tg)
        print(f"      TARGET hold: d v_up cmd (mm/step) r0 {np.median(dv[:,0])*1000:6.2f} r1 {np.median(dv[:,1])*1000:6.2f}  -> approx equilibrium shift {np.median(dv.mean(1))*1000/0.28:5.1f} mm")
```