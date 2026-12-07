HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 88 removed my concern about the pull and hold phases. In both, the handle sits at its limit (median 1.57 rad), where the bump sin(q) + cos(q) - 1 is essentially zero (0.08 in pull, 0.01 in hold), and in the approach it is -0.02 ± 0.04. So a bump-scaled term acts only during the turn. The along-lever error per unit bump is fairly constant through the turn (18-27 mm per unit, 11 at the very end), so a single joint vector scaled by the bump should remove most of the 6-8 mm shortfall.

I will now build this variant (V10) from the robot kinematics. For pre-opening near-handle states I compute the exact orientation-preserving joint shift for a -45 mm hand displacement along the lever, subtract what `A_v4` gives, and take the bump-weighted average of that residual as the joint vector g. The edit then becomes joints' = joints - A·shift - g·bump, with bump an affine function of the shift the edit already estimates, so the rank stays 3 and only a constant is added.

The check before any saving: the realised shift should move to about -44 to -45 mm in every turn bin with normal error near zero, and be unchanged within about 1 mm in approach, pull and hold. If so, I will run the self-consistency action test against V4 next; nothing is saved in this run.

```python
# exact orientation-preserving joint shift for a -45 mm displacement along the lever (kinematics only)
sel = (d_s < 0.10) & (h_s < 0.05)
Osel = O_s[sel]; lsel = l_s[sel]; qsel = Osel[:, 13]
out_ik = ik_displace(Osel[:, 14:21], -0.045 * lsel)
q_new = out_ik[0] if isinstance(out_ik, tuple) else out_ik
p0_, R0_ = fk_full(Osel[:, 14:21]); p1_, R1_ = fk_full(q_new)
print('IK check: |displacement error| max mm', float(np.linalg.norm(p1_ - p0_ + 0.045 * lsel, axis=1).max() * 1e3),
      '| rotation max deg', float(np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n', R1_, R0_) - 1) / 2, -1, 1))).max()))
j_exact = q_new - Osel[:, 14:21]
dl_sel_est = Osel @ L4.T + c4                      # shift as the edit estimates it
b_sel = dl_sel_est @ w_b - 1.0                     # bump feature as the edit will compute it
r_sel = j_exact - dl_sel_est @ A_v4.T              # residual joint shift not captured by constant A
g_vec = (b_sel[:, None] * r_sel).sum(0) / (b_sel ** 2).sum()     # bump-weighted average residual per unit bump
print('n states', int(sel.sum()), '| g (rad per unit bump):', np.round(g_vec, 4))
print('residual joint-shift rms before / after bump term (mrad):', np.round(np.sqrt((r_sel ** 2).mean(0)) * 1e3, 1), '/', np.round(np.sqrt(((r_sel - b_sel[:, None] * g_vec) ** 2).mean(0)) * 1e3, 1))
Q_mid = (Osel[:, 14:21] * (b_sel ** 2)[:, None]).sum(0) / (b_sel ** 2).sum()     # bump-weighted mean configuration (for cos/sin linearisation)

def realised_affine(Aq, gv, O, delta):
    bb = delta @ w_b - 1.0
    q2 = O[:, 14:21] + delta @ Aq.T + bb[:, None] * gv[None, :]
    p0, R0 = fk_full(O[:, 14:21]); p1, R1 = fk_full(q2)
    ang = np.arccos(np.clip((np.einsum('nij,nij->n', R1, R0) - 1) / 2, -1, 1))
    return p1 - p0, ang

dp10, ang10 = realised_affine(A_v4, g_vec, OB, dlt)
rows = []
for pn, mk in phases.items():
    r = dict(phase=pn, n=int(mk.sum()))
    for nm, (v, a_) in (('V4', res['V4']), ('V10', (dp10, ang10))):
        r[nm + ' along'] = (v[mk] * lB[mk]).sum(1).mean() * 1e3; r[nm + ' al_sd'] = (v[mk] * lB[mk]).sum(1).std() * 1e3
        r[nm + ' norm'] = (v[mk] * nB[mk]).sum(1).mean() * 1e3; r[nm + ' up'] = (v[mk] * uB[mk]).sum(1).mean() * 1e3; r[nm + ' rot'] = np.degrees(a_[mk]).mean()
    rows.append(r)
print(pd.DataFrame(rows).round(1).to_string())
# pull states with the handle not yet at its limit
mkp = (hB >= 0.05) & (hB < 0.3) & (qB < 1.45)
print('pull with q<1.45: n=%d  V4 along %.1f  V10 along %.1f mm' % (mkp.sum(), (res['V4'][0][mkp] * lB[mkp]).sum(1).mean() * 1e3, (dp10[mkp] * lB[mkp]).sum(1).mean() * 1e3))
```