HYPOTHESIS: The policy relies on finger force to finish opening while its fingertip is already touching the handle; the target gripper is too weak for that, so finger 0 stalls under the arm's forward push while the policy, reading finger 1 as open, keeps pushing, and later it under-commands the pull because the hold reading looks like an empty gripper.

The rough extrapolation now gives the picture I was looking for. With the depth relief the gripper backs straight off by 1-3.5 cm, keeps its sideways offset, drifts slightly away from the handle base, and returns to contact depth at along-handle offsets of -3.5 to +14 mm in all six cases, where the closed-gripper reactions returned at -15 to -21 mm. The sideways offsets on return (5 to 15 mm) are in cells where open fingers are recorded to reach full depth. The constant joint map behind the depth direction holds across all 120 episodes (depth error 0.7 mm mean, 2.5 mm worst on 25 mm motions; direction cosine 0.98 mean). One flaw showed up: in ep14-like states the base gripper command is positive enough that my -0.6 offset still left it slightly positive, which would step the gripper command toward closing. I will raise that offset to -1.5 so the gripper is firmly commanded open whenever the relief is active. I will also check how saturated the raw depth-joint output gets across all recorded jam states, to confirm the relief size of 2.5 has margin, and how large the approach-phase change from the repurposed units is in commanded millimetres. If these are fine I save this candidate as the new edit, keep a copy in /work/best_3, and update the notes.

```python
WQ2, infoQ2 = build_Q(WORIG_, s=0.29, kappa=2.5, DXm=0.033, da7=-1.5, cgate=4.0, comp_f1=-0.025)
# saturation of the raw outputs in all recorded lag states (reread-only base)
lag_all = np.concatenate([Otg[e][det_tg[e] > 0.5] for e in range(20)] + [Otr[e][det_tr[e] > 0.5] for e in range(100)])
pre_all = policy_forward(WRE_, lag_all)[5]
frict = lag_all[:, 60] > 0.008
print('lag states n=%d (frictional, f0>8mm: %d). raw (pre-clip) output of depth joint 3 in frictional lag states: q50 %.2f q90 %.2f q99 %.2f max %.2f ; relief on joint 3 = %.2f' % (len(lag_all), frict.sum(), *np.quantile(pre_all[frict, 3], [.5, .9, .99, 1.0]), infoQ2['dA'][3]))
aq = a_out(WQ2, lag_all[frict]); d = local_disp(aq)
print('frictional lag states with candidate: depth cmd q05 %.1f q50 %.1f q95 %.1f ; frac >= -5: %.3f ; a7 q50 %.2f q95 %.2f max %.2f' % (*np.quantile(d[:, 0], [.05, .5, .95]), (d[:, 0] >= -5).mean(), *np.quantile(aq[:, 7], [.5, .95, 1.0])))
print('   sideways cmd mean %.1f (reread-only %.1f) ; along-handle cmd mean %.1f (reread-only %.1f)' % (d[:, 1].mean(), local_disp(a_out(WRE_, lag_all[frict]))[:, 1].mean(), d[:, 2].mean(), local_disp(a_out(WRE_, lag_all[frict]))[:, 2].mean()))
# approach / non-gated phases: change in commanded displacement vs original
for nm, O in [('TRAIN', Otr), ('TARGET', Otg)]:
    S = O.reshape(-1, 64)
    gA, gB, gC = gates_Q(WQ2, S, infoQ2)
    off = (gA < 0.02) & (gB < 0.02) & (gC < 0.02)
    ao = a_out(WORIG_, S[off]); ar = a_out(WRE_, S[off]); aq_ = a_out(WQ2, S[off])
    dd = local_disp(aq_) - local_disp(ar)
    print('%s gates off (n=%d): candidate vs reread-only commanded displacement difference: mean abs [x y z] %s mm/step, q99 of norm %.2f ; action diff norm mean %.4f max %.3f ; a7 diff mean abs %.4f, sign flips of a7 vs reread-only: %.4f' % (nm, off.sum(), np.abs(dd).mean(0).round(2), np.quantile(np.linalg.norm(dd, axis=1), .99), np.linalg.norm(aq_ - ar, axis=1).mean(), np.linalg.norm(aq_ - ar, axis=1).max(), np.abs(aq_[:, 7] - ar[:, 7]).mean(), (np.sign(aq_[:, 7]) != np.sign(ar[:, 7])).mean()))
print('\nper jam set with final candidate: [x y z] a7 | gates A B C')
for k_, S in sets_.items():
    aq = a_out(WQ2, S); gA, gB, gC = gates_Q(WQ2, S, infoQ2)
    print('  %-16s %s %+.2f | %.2f %.2f %.2f' % (k_, local_disp(aq).mean(0).round(0), aq[:, 7].mean(), gA.mean(), gB.mean(), gC.mean()))
```