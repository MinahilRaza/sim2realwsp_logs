HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks. The hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

WG4 is saved and backed up. The hold analysis shows the policy's hold is only weakly anchored to perceived height: perceiving the whole held system 5 mm higher reduces its up command by just 0.05/0.20 mm/step per mm (robot0/robot1). E1's +3.7/+7.6 mm/step gain therefore cannot be converted reliably into a height. A linear extrapolation (about 4.4 cm) is beyond the 2.8 cm a true set-point shift would give, so I take the direction (higher hold, which helps the marginal 10.4-11.4 cm cases) as reliable but not the size.

Next I'll look at the 33-39% of recorded target stall states where the gate does not fire. If most sit just outside the 13 cm radius, the remaining stalls come from another contact (the inner handle bar or a pot corner) and the radius should not simply be widened, since that would block side-bar grasps. If most sit just below the 1.2 cm band edge, lowering that edge is cheap (sensitivity showed no cost). I'll print their radius, height, side offset and seeds, together with the gate's response to them.

```python
for r in (0,1):
    st_ = [p for p in stall_sel(Otg, r, 60, 499) if p[2] < 0.002]
    Os_ = np.stack([Otg[e, t] for e, t, _ in st_]); es_ = np.array([e for e, t, _ in st_])
    Gi = gate_band_spec4[0](Os_, r); unc = Gi < 0.5
    R_ = potframe(Os_, r)*100; rh_ = np.linalg.norm((Os_[:, cs[r][3]] - Os_[:, :3])[:, :2], axis=1)*100
    print(f"r{r}: stall states {len(Os_)}, uncovered {unc.sum()} ({unc.mean():.2f})")
    print(f"   uncovered: rh p10/50/90 {np.round(np.percentile(rh_[unc],[10,50,90]),1)}  up p10/50/90 {np.round(np.percentile(R_[unc,2],[10,50,90]),1)}  out med {np.median(R_[unc,0]):.1f} side med {np.median(R_[unc,1]):.1f}")
    print(f"   covered  : rh p10/50/90 {np.round(np.percentile(rh_[~unc],[10,50,90]),1)}  up p10/50/90 {np.round(np.percentile(R_[~unc,2],[10,50,90]),1)}")
    print(f"   uncovered by seed: {dict(zip(*np.unique(tg['seed'][es_[unc]], return_counts=True)))} | covered by seed: {dict(zip(*np.unique(tg['seed'][es_[~unc]], return_counts=True)))}")
    below = unc & (R_[:, 2] < 1.2); outside = unc & (rh_ >= 13.0)
    print(f"   uncovered because below band: {below.sum()}, because rh>=13: {outside.sum()}, both: {(below & outside).sum()}")
```