HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks. The hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

The gain is robust. Across all parameter variations the target P(no wedge, both arms) stays at 0.67-0.80 versus 0.618 for E1 alone, and training stays at 0.82-0.84. Band edges and radius matter little. Gate strength matters most: shoulder strength 2 gives 0.672, 3 gives about 0.74 and 4 gives 0.796. WG3 keeps the target hold up-command closer to E1 than WG2 does (26.1 versus 25.5 mm/step for robot0), so WG3 is the better build. The strength should be set by a physical requirement rather than by the surrogate score. At stalled states the gate must cancel the policy's descent drive so that the contact is unloaded (commanded up ≥ 0) while the lateral command stays intact. I'll measure, at the recorded target stall states and the gate-on states in training, the commanded up and outward motion for strengths 2-5. I'll then choose the smallest strength that unloads about 90% of stalls. If 3 already does, I keep it; if it takes 4, I rebuild with 4.

```python
def gated_cmd_stats(Os_, r, k2, k4=0.5):
    gs_ = make_gate_band(use_open=False, k2=k2, k4=k4)
    a_g = gated_out(WV, Os_, gs_)[:, 8*r:8*r+7]
    v_ = cart_from_a(Os_, a_g, r)*1000; G_ = gs_[0](Os_, r) > 0.5
    return G_.mean(), np.mean(v_[G_, 2] > 0) if G_.any() else np.nan, np.median(v_[G_], 0) if G_.any() else None
for r in (0,1):
    st_ = [p for p in stall_sel(Otg, r, 60, 499) if p[2] < 0.002]; Os_ = np.stack([Otg[e, t] for e, t, _ in st_])
    # training approach states where gate fires
    Otr_a = Otr[:, :80].reshape(-1, 119); Gtr_ = gate_band_spec[0](Otr_a, r) > 0.5; Otr_g = Otr_a[Gtr_]
    for k2_t in (2.0, 3.0, 4.0, 5.0):
        f1, up1, med1 = gated_cmd_stats(Os_, r, k2_t); f2, up2, med2 = gated_cmd_stats(Otr_g, r, k2_t)
        print(f"r{r} k2={k2_t}: TG stall (n={len(Os_)}, gate-on {f1:.2f}) frac up>0 {up1:.2f} med out/side/up {np.round(med1,1)} | TR approach gate-on (n={len(Otr_g)}) frac up>0 {up2:.2f} med {np.round(med2,1)}")
```