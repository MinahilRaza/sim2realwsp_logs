HYPOTHESIS: The target pot is ~20% larger: bar, rim and wall sit 2.8 cm higher and 1.4 cm further out relative to the robots. (1) The far-approach descent is a large, saturated feedforward drive that does not read handle height, so the gripper reaches bar/rim level ~5 cm inward and wedges with fingers on the bar/rim. (2) The hold set-point is in proprioceptive coordinates, leaving the bottom marginal.

Run 60 shows the far-approach descent is not concentrated in a few phase-specific units. It is spread over 30-68 layer-2 units and is hugely saturated (pre-clip −40 to −60 mm/step against a clip-limited ~17), and many of those units also contribute in the hold. So a unit-level "slow the descent" edit is not clean, and output scaling would need gating. An alternative to prevention is escape. Training also stalls above the bar sometimes (14-40% for robot0) yet ends 90% successful, so the policy may already have a recovery behaviour that the target jam fails to trigger. I will find training episodes whose grip site dwelt in the target-jam region (out < −3.5 cm, 1.2 < up < 3.5 cm, |lat| < 3 cm) for ≥10 steps, and compare what the policy commanded there and how they resolved with the recorded target jams. If training recoveries involve an upward/outward command that target jams lack, I can look for the input that gates it.

```python
def jam_region(R): return (R[..., 0] < -0.035) & (R[..., 2] > 0.012) & (R[..., 2] < 0.035) & (np.abs(R[..., 1]) < 0.03)
for name, O, A, S in [('TRAIN', Otr, Atr, S_tr), ('TARGET', Otg, Atg, S_tg)]:
    for r in (0,1):
        R = potframe(O, r); jr = jam_region(R[:, :200])
        dwell = np.array([np.max(np.convolve(jr[e].astype(float), np.ones(10), 'valid')) >= 10 for e in range(len(O))])
        print(f"{name} r{r}: episodes with >=10-step jam dwell: {dwell.sum()}/{len(O)}; success among them {S[dwell].mean() if dwell.any() else np.nan:.2f}, among others {S[~dwell].mean():.2f}")
        ee = np.where(dwell)[0][:8]
        for e in ee:
            ts = np.where(jr[e])[0]; t0, t1 = ts[0], ts[-1]
            # leaving: next 10 steps after last jam step
            v = cmdv(Wo, O[e, ts], r)[0]; ax = potaxes(O[e, ts], r); vl = np.einsum('naj,nj->na', ax, v)
            exitpos = R[e, min(t1+10, 199)]
            print(f"    ep{e} seed{int((tr if name=='TRAIN' else tg)['seed'][e])} jam t{t0}-{t1} ({len(ts)} steps) cmd(out,lat,up) {np.round(vl.mean(0)*1000,1)} grip {A[e, ts, 8*r+7].mean():.2f} -> rel 10 steps after {np.round(exitpos*100,1)}  grasp{r} first {(tr if name=='TRAIN' else tg)['phase_first_step'][e, 2+r]}  succ {int(S[e])}")
```