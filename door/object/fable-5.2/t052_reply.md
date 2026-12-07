HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The midpoint map V3 improves the turn, release, pull and hold phases (command mismatch 2.8-3.2 mm/step against 3.7-4.2 for V1; achieved inward shift 39-44 mm) but leaves the same 7 mm upward error in the near approach. So that error is not second-order kinematics; it comes from averaging the horizontal columns over all low-handle-angle states, including the far reach from the home pose, where the arm configuration is different. Precision matters in the near approach, where the door-side finger has to pass around the lever tip, not during the far reach. I will therefore build V4: the same midpoint construction, but averaging the horizontal columns only over states where the hand is within 10 cm of the handle (still weighted by cos² of the handle angle), using all successful training states instead of the 3000-state subsample. I expect the near-approach placement error to drop to about 1-2 mm while the turn and hold phases stay close to V3; if the turn phase degrades as it did for V2, I keep V3.

```python
# V4: midpoint inverse-Jacobian average over ALL successful training states; xy columns only from states near the handle (d<0.10)
ok_ep = np.where(suc_tr)[0]
O_big = obs_trn[ok_ep].reshape(-1, 64).astype(np.float64)
l_big = LEV[ok_ep].reshape(-1, 3); d_big = np.linalg.norm(O_big[:, 10:13], axis=1); qh_big = O_big[:, 13]
sub = np.arange(0, len(O_big), 4)                                   # every 4th state (deterministic) to keep it light
O_s = O_big[sub]; l_s = l_big[sub]; d_s = d_big[sub]; qh_s = qh_big[sub]
q_hab_s = O_s[:, 14:21]; q_true_s = ik_displace(q_hab_s, -0.045 * l_s); q_mid_s = 0.5 * (q_hab_s + q_true_s)
Jm_s, _, _ = jac6(q_mid_s); Jp_s = np.linalg.pinv(Jm_s)[:, :, :3]
near_w = (d_s < 0.10).astype(float)
w_xy = np.cos(qh_s) ** 2 * near_w; w_z = np.sin(qh_s) ** 2 * near_w
print("n states", len(O_s), "| sum w_xy", w_xy.sum().round(1), "sum w_z", w_z.sum().round(1), "| frac near", near_w.mean().round(3))
A_v4 = np.c_[(Jp_s[:, :, :2] * w_xy[:, None, None]).sum(0) / w_xy.sum(), (Jp_s[:, :, 2] * w_z[:, None]).sum(0) / w_z.sum()]
Qxy4 = (q_mid_s * w_xy[:, None]).sum(0) / w_xy.sum(); Qz4 = (q_mid_s * w_z[:, None]).sum(0) / w_z.sum()
G_V4 = G_from_A(A_v4, Qxy4, Qz4)
print("A_v4\n", A_v4, "\n|A_v4-A_v3| max", np.abs(A_v4 - A_v3).max())
report3({'V3': (A_v3, G_V3), 'V4': (A_v4, G_V4)})
```