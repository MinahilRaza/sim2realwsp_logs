HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 102 gave three robustness results for the saved edit (V10). First, the change to W0 is rank 3 and confined to eight input columns: door position, handle position, hinge angle and handle angle. No column for joint angles, velocities or hand pose is changed, so the arm's own feedback path is untouched and the edit only alters where the policy believes the handle is. Second, predicted hook depth with V10 is now training-like through the whole turn: median 30-39 mm (training 34-36), 5th percentile 19-30 mm (training 23-26), minimum 10-19 mm (training 14-16), and it stays positive with margin for tip positions of -18 and -22 mm. Third, across the 94 start states the realised shift is -43.9 ± 0.4 mm in approach and -44.0 ± 0.8 mm in the turn, with no meaningful yaw trend. The pull overshoots (-49.7 ± 2.8 mm, up to -55.9 mm at low yaw), which only adds hook depth and brings the palm corner nearer the handle base.

One point about how the constants were obtained should be tested: the joint matrix A and the bump vector g are averages over kinematic quantities evaluated on the recorded training configurations. To show they are properties of the robot and task geometry and not of particular episodes, I will recompute both from half of the episodes (even positions) and evaluate the realised shift on the other half. If the constants and the held-out shifts agree with the full-data values to within about a millimetre, the edit does not depend on individual recorded episodes. This is a check only; nothing is saved.

```python
# split successful training episodes into two halves by position
ep_of_s = np.repeat(np.arange(len(succ_tr)), 125)            # O_s = every 4th state of each successful episode (94 x 125)
print('O_s layout check:', O_s.shape[0] == len(succ_tr) * 125, bool(np.array_equal(O_s[:125], TR['obs'][succ_tr[0]][::4])))
half = (ep_of_s % 2 == 0)

def build_consts(mask_states):
    near_ = ((d_s < 0.10) & mask_states).astype(float)
    wxy = near_ * np.cos(q_s) ** 2; wz = near_ * np.sin(q_s) ** 2
    A_ = np.c_[(Jp_s[:, :, :2] * wxy[:, None, None]).sum(0) / wxy.sum(), (Jp_s[:, :, 2] * wz[:, None]).sum(0) / wz.sum()]
    sel_ = (d_s < 0.10) & (h_s < 0.05) & mask_states
    Os_ = O_s[sel_]; ls_ = l_s[sel_]
    qn = ik_displace(Os_[:, 14:21], -0.045 * ls_)
    qn = qn[0] if isinstance(qn, tuple) else qn
    dle = Os_ @ L4.T + c4; bb = dle @ w_b - 1.0
    rr = (qn - Os_[:, 14:21]) - dle @ A_.T
    g_ = (bb[:, None] * rr).sum(0) / (bb ** 2).sum()
    return A_, g_, int(sel_.sum())

A_h, g_h, n_h = build_consts(half)
A_f, g_f, n_f = build_consts(np.ones(len(O_s), bool))
print('full-data constants reproduce saved ones: |A diff| %.1e, |g diff| %.1e' % (float(np.abs(A_f - A_v4).max()), float(np.abs(g_f - g_vec).max())))
print('half-data vs full-data: max |A diff| %.4f (scale %.2f), max |g diff| %.4f (scale %.3f), n states for g: %d vs %d' % (float(np.abs(A_h - A_v4).max()), float(np.abs(A_v4).max()), float(np.abs(g_h - g_vec).max()), float(np.abs(g_vec).max()), n_h, n_f))

# held-out evaluation: constants from even episodes, realised shift on odd episodes (all 500 steps)
ep_of_B = np.repeat(np.arange(len(succ_tr)), 500)
held = ep_of_B % 2 == 1
dp_h, ang_h = realised_affine(A_h, g_h, OB, dlt)
rows = []
for pn, mk in phases.items():
    m2_ = mk & held
    if m2_.sum() < 3: continue
    rows.append(dict(phase=pn, n=int(m2_.sum()),
                     half_al=(dp_h[m2_] * lB[m2_]).sum(1).mean() * 1e3, full_al=(dp10[m2_] * lB[m2_]).sum(1).mean() * 1e3,
                     half_n=(dp_h[m2_] * nB[m2_]).sum(1).mean() * 1e3, full_n=(dp10[m2_] * nB[m2_]).sum(1).mean() * 1e3,
                     half_u=(dp_h[m2_] * uB[m2_]).sum(1).mean() * 1e3, full_u=(dp10[m2_] * uB[m2_]).sum(1).mean() * 1e3,
                     max_abs_diff_mm=np.linalg.norm(dp_h[m2_] - dp10[m2_], axis=1).max() * 1e3))
print(pd.DataFrame(rows).round(2).to_string())
```