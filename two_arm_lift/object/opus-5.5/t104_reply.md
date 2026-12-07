HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks. The hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

The normalisation vector is restored exactly: WV and WG2 are re-derived with zero difference, and only the three build functions read `s_`, so no other result was contaminated. I'll now finish the cut-off comparison. I'll build WG3 with the units re-selected for low effect in both the approach and the hold, and compare its side effects and surrogate approach metrics with WG2. In the same run I'll check the built gate's activity in recorded hold and grasp states. WG3 replaces WG2 only if its approach-phase side effect is clearly lower at equal gate fidelity and surrogate performance.

```python
WG3 = build_gate_band(WV, L0U2, L1U2, mu0, mu1)
_, _, _, _, h1g3, outg3 = policy_forward(WG3, Ocat); h1g3 = np.asarray(h1g3); outg3 = np.clip(np.asarray(outg3), -1, 1)
_, _, _, _, h1g2, outg2 = policy_forward(WG2, Ocat); h1g2 = np.asarray(h1g2); outg2 = np.clip(np.asarray(outg2), -1, 1)
for r in (0,1):
    Gi = gate_band_spec[0](Ocat, r)
    for wn_, hh_, LU_ in [('WG2', h1g2, L1U), ('WG3', h1g3, L1U2)]:
        Gb = (hh_[:, LU_[r]] + 1)/2
        print(f"{wn_} r{r}: built vs ideal corr {np.corrcoef(Gb, Gi)[0,1]:.3f} mean|diff| {np.mean(np.abs(Gb-Gi)):.4f}")
for nm_, m__ in [('t<80', tix < 80), ('t>=100', tix >= 100)]:
    for wn_, og_ in [('WG2', outg2), ('WG3', outg3)]:
        d_ = og_[m__] - ref_[m__]
        print(f"  {nm_} {wn_} vs WV+ideal: rms {np.sqrt(np.mean(d_**2)):.4f} p99 {np.percentile(np.abs(d_),99):.3f} j2 bias {d_[:,1].mean():.3f}/{d_[:,9].mean():.3f}")
# built gate activity in recorded grasped (t>=60) states
for nm_, Oarr, D in [('TRAIN', Otr, tr), ('TARGET', Otg, tg)]:
    off_ = 0 if nm_ == 'TRAIN' else len(Otr)*500
    n_ep = len(Oarr)
    for r in (0,1):
        gm_ = D['phases'][:, :, 2+r].copy(); gm_[:, :60] = False; gm_flat = gm_.reshape(-1)
        Gb2 = (h1g2[off_:off_+n_ep*500, L1U[r]] + 1)/2
        print(f"{nm_} r{r}: WG2 built gate on in grasped states {np.mean(Gb2[gm_flat] > 0.5):.4f}, mean G in grasped {Gb2[gm_flat].mean():.4f}")
for env_, O_ in [('TG', O0_tg), ('TR', O0_tr)]:
    TR_, AC_ = surrogate_pre(WG3, O_, T=61); summarize4(env_+' WG3', TR_); summarize2(env_+' WG3', TR_, AC_)
```