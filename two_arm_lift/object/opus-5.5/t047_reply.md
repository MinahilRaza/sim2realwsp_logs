HYPOTHESIS: The target pot is ~20% larger: its wall and rim are 1.4 cm further out and 2.8 cm higher, as are the handles. The policy's approach path is essentially the training absolute path, so at t≈20 its inner finger lands on the target rim (rim face at 0.074-0.084 m from the centre, the finger at ~0.079), descent stops at z≈17.8 cm, and the gripper never closes. Successes only escape this after a delay and then hold the bottom low.

Run 46 shows the mechanism directly:
- At t=20 the eef is at the same absolute radial position as in training (~0.12 m from the pot centre).
- Training continues descending (z 16.6 → 13.3), whereas target failures freeze at z 17.7-17.9 with out −5 cm while still commanding down and out.
- Even target successes sit on the rim until t≈40 before slipping down.

The candidate fix is to translate each robot's perceived state by −Δ_r (Δ_r = 1.4 cm out + 2.8 cm up) so that the local scene matches training. This only works if the policy's height is closed-loop on its perceived state: run 44 showed almost zero local vertical feedback during the approach, which would make a perceived vertical shift pass straight through. I will test across the 100 training episodes whether the initial eef height (which varies with joint noise) propagates to the grasp height (slope ≈1: open-loop descent) or is corrected (slope ≈0: feedback somewhere, e.g. later in the approach).

```python
from numpy.polynomial import polynomial as Pn
for r in (0,1):
    z = Otr[..., cs[r][3]][..., 2]; R = potframe(Otr, r)
    gf = tr['phase_first_step'][:, 2+r]; ok = gf >= 0
    z0 = z[:,0]; zg = np.array([z[e, gf[e]] if gf[e]>=0 else np.nan for e in range(100)])
    o0 = R[:,0,0]; og = np.array([R[e, gf[e],0] if gf[e]>=0 else np.nan for e in range(100)])
    print(f"robot{r}: z0 std {z0.std()*100:.2f}cm, z@grasp std {np.nanstd(zg)*100:.2f}cm, slope z@grasp~z0 {np.polyfit(z0[ok], zg[ok],1)[0]:.2f}, "
          f"slope z@t35~z0 {np.polyfit(z0, z[:,35],1)[0]:.2f}, z@t15~z0 {np.polyfit(z0, z[:,15],1)[0]:.2f}, z@t25~z0 {np.polyfit(z0, z[:,25],1)[0]:.2f}")
    print(f"   out0 std {o0.std()*100:.2f}, out@grasp std {np.nanstd(og)*100:.2f}, slope {np.polyfit(o0[ok], og[ok],1)[0]:.2f}; rel_up0 std {R[:,0,2].std()*100:.2f} -> rel_up@t35 std {R[:,35,2].std()*100:.2f} slope {np.polyfit(R[:,0,2], R[:,35,2],1)[0]:.2f}")
    # vertical command vs height, during t 20-40 in training: does v_up depend on rel_up there?
    q = Otr[:, :, cs[r][0]]
    tt = slice(20, 45); Os = Otr[:, tt].reshape(-1,119)
    vz = cmdv(Wo, Os, r)[0][:, 2]; ru = R[:, tt, 2].ravel(); ro = R[:, tt, 0].ravel()
    X = np.stack([ru, ro, np.ones_like(ru)],1); coef = np.linalg.lstsq(X, vz, rcond=None)[0]
    print(f"   data regression v_up(step, mm) ~ rel_up, rel_out (t20-45): {np.round(coef[:2],3)} (per m), intercept {coef[2]*1000:.2f}mm")
# local vertical gains at later approach states (t 20-45) for training
Otl = Otr[:, 20:45].reshape(-1,119)[rng.choice(100*25, 600, replace=False)]
for r in (0,1):
    res = gains(Wo, Otl, r, kinds=('goal','robot'))
    print(f"TRAIN t20-45 robot{r}", {k: np.round(v[0],3).tolist() for k,v in res.items()})
```