HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The identity holds to 5e-14 and clipping is unaffected, and the per-episode prediction for V4 reproduces the training crossing geometry well: with the tip at -20 mm the crossing clearance is 1.1/2.0/5.6 mm (min/5%/median) against 1.0/1.8/6.0 in training. The hook in the early turn is weaker than in training, though: overlap 7.5/16.4/27.1 mm against 14.8/23.6/34.3, and the finger sits 15.3 mm behind the lever's centre plane instead of 20.7 mm, i.e. just at the lever's back face. Both deficits come from the turn phase, where V4's vertical column (averaged over time and therefore dominated by the long door-open hold) leaves the hand 7 mm too far out and 5 mm too far from the door. The turn with the door still latched is the phase where the observed failure happens, so the vertical column should be accurate there. I will compare two principled reweightings of the vertical column, keeping V4's horizontal columns: V5 averages only over door-closed turning states, and V6 gives equal total weight to the turn, pull and hold phases. I judge them by placement error per phase and by the same per-episode crossing and hook margins.

```python
h_s = O_s[:, 6]
def build_A(w_xy_, w_z_):
    A_ = np.c_[(Jp_s[:, :, :2] * w_xy_[:, None, None]).sum(0) / w_xy_.sum(), (Jp_s[:, :, 2] * w_z_[:, None]).sum(0) / w_z_.sum()]
    Qxy_ = (q_mid_s * w_xy_[:, None]).sum(0) / w_xy_.sum(); Qz_ = (q_mid_s * w_z_[:, None]).sum(0) / w_z_.sum()
    return A_, G_from_A(A_, Qxy_, Qz_)
s2 = np.sin(qh_s) ** 2 * near_w
w_z5 = s2 * (h_s < 0.05)                                                    # V5: door-closed turning states only
ph_turn = (h_s < 0.05); ph_pull = (h_s >= 0.05) & (h_s < 0.3); ph_hold = (h_s >= 0.3)
w_z6 = s2 * (ph_turn / (s2 * ph_turn).sum() + ph_pull / (s2 * ph_pull).sum() + ph_hold / (s2 * ph_hold).sum())   # V6: equal total weight per phase
A_v5, G_V5 = build_A(w_xy, w_z5); A_v6, G_V6 = build_A(w_xy, w_z6)
print("z-column weights: V4 share of turn/pull/hold = %.2f/%.2f/%.2f" % ((s2 * ph_turn).sum() / s2.sum(), (s2 * ph_pull).sum() / s2.sum(), (s2 * ph_hold).sum() / s2.sum()))
print("A z-columns  V4:", A_v4[:, 2].round(2), "\n             V5:", A_v5[:, 2].round(2), "\n             V6:", A_v6[:, 2].round(2))
report3({'V4': (A_v4, G_V4), 'V5': (A_v5, G_V5), 'V6': (A_v6, G_V6)})
for nm_, A_ in [('V5', A_v5), ('V6', A_v6)]:
    Dt_, _ = true_dataset(A_)
    for tip in [-18.0, -20.0, -22.0]:
        M_ = margins(Dt_, tip)
        print(f"  {nm_}, tip {tip:+.0f}: crossing clearance min/5%/50% = {M_.cross_clear.min():.1f}/{M_.cross_clear.quantile(.05):.1f}/{M_.cross_clear.median():.1f} (frac<0: {(M_.cross_clear<0).mean():.2f}) | overlap min/5%/50% = {M_.overlap.min():.1f}/{M_.overlap.quantile(.05):.1f}/{M_.overlap.median():.1f} (frac<14.8: {(M_.overlap<14.8).mean():.2f}) | hook_y mean {M_.hook_y.mean():.1f}")
```