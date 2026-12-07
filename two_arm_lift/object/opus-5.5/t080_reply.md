HYPOTHESIS: The target pot is ~20% larger and heavier (bar/rim/wall 2.8 cm higher, 1.4 cm further out relative to the robots). The policy reads its own height proprioceptively against a fixed expected handle height, so it holds the pot ~2.8 cm too low for this pot's geometry; on approach, its saturated shoulder-driven path passes over the wall with too little clearance and wedges.

Run 79 shows robot1 holds the pot with its elbow at the joint limit (q4 ≈ −3.07 in ≥10% of hold states, median −2.99), so no constant joint shift can produce a uniform Cartesian shift for robot1 in both approach and hold. I will use one consistent rule for both robots: an in-plane (joints 2/4/6) solve at the median pose over approach and hold states. For robot1 this gives −29 mm on approach/start and −18 mm in the hold, a compromise that avoids over-shifting the approach (which would make it hover and close early). I now:
- build the vertical-translation edit exactly as an affine map of the normalized inputs folded into W0/b0 (joint_pos shift, exact cos/sin rotation, eef z −2.8 cm, handle z −2.8 cm, pot z −1.4 cm, g2h unchanged),
- verify that it reproduces the ideal observation transform to float precision on recorded data,
- check that no normalized input is pushed against the ±10 clip,
- write the notes file.

```python
DQV = {}
for r in (0,1):
    qh = Otr[:, 150:][Ptr[:, 150:, 2] & Ptr[:, 150:, 3] & Ptr[:, 150:, 5]][:, cs[r][0]]
    qa = Otr[:, 15:35].reshape(-1,119)[:, cs[r][0]]
    DQV[r] = planar_dq(np.median(np.concatenate([qa, qh[::5]]), 0), r)
    shift_report(DQV[r], r, f"robot{r} planar@median(appr+hold) [rule used for both]")
m_ = NORM['obs_mean']; s_ = np.sqrt(NORM['obs_var'] + NORM['epsilon'])
def affine_raw(dq, dz_robot=-0.028, dz_pot=-0.014):
    A = np.eye(119); c = np.zeros(119)
    for r in (0,1):
        jp, jc, js, ep = cs[r]
        jpi = np.arange(119)[jp]; jci = np.arange(119)[jc]; jsi = np.arange(119)[js]
        for j in range(7):
            d = dq[r][j]; cd, sd = np.cos(d), np.sin(d)
            c[jpi[j]] += d
            A[jci[j], jci[j]] = cd; A[jci[j], jsi[j]] = -sd
            A[jsi[j], jsi[j]] = cd; A[jsi[j], jci[j]] = sd
        c[np.arange(119)[ep][2]] += dz_robot
        c[np.arange(119)[sl('handle%d_xpos'%r)][2]] += dz_robot
    c[2] += dz_pot
    return A, c
def perceive_affine(O, A, c): return O @ A.T + c
def fold_into_W0(W, A, c):
    W = {k: v.copy() for k, v in W.items()}
    M = (A * s_[None, :]) / s_[:, None]            # D^-1 A D
    v = (A @ m_ + c - m_)/s_
    W['b0'] = W['b0'] + W['W0'] @ v
    W['W0'] = W['W0'] @ M
    return W
Av, cv = affine_raw(DQV)
WV = fold_into_W0(Wo, Av, cv)
Ochk = np.concatenate([Otr.reshape(-1,119)[::11], Otg.reshape(-1,119)[::3]])
d = np.abs(preact(WV, Ochk) - preact(Wo, perceive_affine(Ochk, Av, cv))).max()
xn = (perceive_affine(Ochk, Av, cv) - m_)/s_
print("max |pre-act diff| weight-edit vs ideal transform:", d, "  frac of samples with any |x|>=10 (orig / perceived):", (np.abs((Ochk-m_)/s_) >= 10).any(1).mean(), (np.abs(xn) >= 10).any(1).mean())
notes = """# NOTES (session 2, runs 41-79)
## Findings
- Target pot ~20% bigger (half-size 0.084 vs 0.07): bar/rim/wall 2.8 cm higher, 1.4 cm further out rel. robots; heavier (wedges: pot moves 0.12 vs 0.30 cm, hold cmd larger).
- Original target success est. ~27% (seeds 0-11: 2/12 succ; 8 more succ needed up to seed 36).
- Approach: descent = saturated shoulder j2 (pre-act ~3 far, ~1 at 1.5-3cm, ~0 at bar), gated by PROPRIOCEPTIVE height; j2 also gives most retract.
  No far-phase vertical feedback on g2h_z (gain ~0). Target start rel. bar: (-8.4 out, +5.4 up) vs train (-7, +8.1): inner finger hits rim / outer on bar -> wedge.
  Training wedges (11% r0) have start rel_out -8.8 vs -7.0 (same mechanism), resolve by sliding; target wedges persist (heavier pot).
- Hold: soft set-point in perceived scene height (dv_up/dz scene -0.25..-0.32, robots -0.66/-0.53, pot_pos ~0). Target hold bottom ~11.5cm (marginal).
- Surrogate (free-space, analytic kp=50 crit-damped joint model + FK, validated 0.5-0.7cm @t<=20): tools in kernel (surrogate_t, surrogate_pre).
## Edits tried (surrogate / offline)
- Ideal perceived translation (full or vertical): approach ~unchanged (feedforward descent); vertical-only raises hold cmd +2.9/+4.6 mm/step (~+1.2cm est), full only +1.4/+1.8.
- j2 row scaling: little approach gain, hold sag 1.3-4.5 cm -> rejected. Coupling j2/j4 to own grip pre-act: deadlock (hover) -> rejected.
- g2h out exaggeration: no gain. Ideal gated clearance (low & inside & open): helps r1 a lot, r0 partly; needs bilinear gate (~12 units) -> costly fallback.
## Current plan
- E1 = vertical perceived translation (joint shift via planar j2/j4/j6 dq at median appr+hold pose, exact cos/sin rotation; eef/handle z -2.8cm, pot z -1.4cm) folded in W0/b0.
"""
open('/work/notes.md', 'w').write(notes)
```