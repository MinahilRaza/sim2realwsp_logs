HYPOTHESIS: The target environment adds delta(t) = constant world-frame offset b ≈ (+0.015, +0.015, 0) m plus white noise (3 mm/axis) to the observed carton position; the policy is steered mainly through the milk_to_eef_pos inputs, where the offset appears as R(t)^T·b, so the hand settles with the real carton ~2 cm off-centre along the finger-closing axis and the grasp fails or is delayed.

The saved edit (W0 eef_quat columns and b0 only) passes the stated checks from the stored tensors: rms joint-action error 0.007 near the carton and 0.002 while holding on offset-corrupted training states, 0.006-0.007 on recorded target states, the same with noise added, and the matched step-0 mismatch drops from 0.026 to 0.0115 against a noise floor of 0.0097. What remains is robustness of the design choices rather than of the offset estimate: the nominal orientation q0 and the lambda term were computed from the training rollouts, so I want to show the result does not depend on which episodes were used. I will do a split-half test (derive q0 and lambda from episodes 0-49, evaluate on 50-99 and the reverse), look at the worst episode among all 100 training and 20 target episodes, and then record everything in the notes. I am not selecting among these variants; the saved edit stays unless a problem appears.

```python
def build_from(sel_states, b=b_fix):
    q0_ = qa[sel_states].mean(0); q0_ /= np.linalg.norm(q0_)
    C_ = (qa[sel_states] - q0_).T @ (qa[sel_states] - q0_)
    M_ = quad_forms(b); lam_ = np.array([-np.trace(M_[k] @ C_) / np.trace(C_) for k in range(3)])
    return build_input_fix(b, 'taylor', q0=q0_, lam=lam_), q0_, lam_

ep_id = np.repeat(np.arange(E), T)
print('split-half test of the operating point (q0, lambda): derive on one half of the training episodes, evaluate on the other half')
for nm, fit_half, ev_half in [('fit 0-49, eval 50-99', ep_id < 50, ep_id >= 50), ('fit 50-99, eval 0-49', ep_id >= 50, ep_id < 50)]:
    Wh, q0h, lamh = build_from(sel_op & fit_half)
    a = policy_act(Wh, Oc.reshape(-1, 64)); da = a - a_clean
    m1 = flat(near) & ev_half; m2 = flat(grasped) & ev_half
    print(f'   {nm}: q0 {np.round(q0h,3)} | held-out rms joint-action error near {np.sqrt((da[m1][:, :7]**2).mean()):.4f}, grasped {np.sqrt((da[m2][:, :7]**2).mean()):.4f}, grip flips near {(np.sign(a[m1][:,7])!=np.sign(a_clean[m1][:,7])).mean():.4f}')

# per-episode worst case of the SAVED edit
a_fix = policy_act(Wf, Oc.reshape(-1, 64)).reshape(E, T, 8); da = a_fix - a_clean.reshape(E, T, 8)
a_nofix = policy_act(W_orig, Oc.reshape(-1, 64)).reshape(E, T, 8); dn = a_nofix - a_clean.reshape(E, T, 8)
crit = near | grasped
ep_rms = np.array([np.sqrt((da[i][crit[i]][:, :7]**2).mean()) if crit[i].any() else np.nan for i in range(E)])
ep_rms0 = np.array([np.sqrt((dn[i][crit[i]][:, :7]**2).mean()) if crit[i].any() else np.nan for i in range(E)])
ep_res = np.array([res_tr[i][crit[i]].max() if crit[i].any() else np.nan for i in range(E)])
print('\nTRAIN states, per episode (near-carton + grasped steps): rms joint-action error with fix: median %.4f, 90th pct %.4f, worst %.4f (episode %d) | without fix: median %.3f, best %.3f' %
      (np.nanmedian(ep_rms), np.nanpercentile(ep_rms, 90), np.nanmax(ep_rms), int(np.nanargmax(ep_rms)), np.nanmedian(ep_rms0), np.nanmin(ep_rms0)))
print('   worst residual offset per episode (mm): median %.2f, 90th pct %.2f, max %.2f' % (np.nanmedian(ep_res), np.nanpercentile(ep_res, 90), np.nanmax(ep_res)))
a_fg = policy_act(Wf, OG.reshape(-1, 64)).reshape(20, T, 8); dg = a_fg - a_ref_tg.reshape(20, T, 8)
dg0 = tg['actions'] - a_ref_tg.reshape(20, T, 8)
critg = near_g | phg[:, :, 1]
print('TARGET states, per episode: seed / success / rms error with fix / without fix')
print('   ' + '  '.join(f'{int(tg["seed"][j])}:{"S" if tg["success"][j] else "F"}:{np.sqrt((dg[j][critg[j]][:, :7]**2).mean()):.3f}/{np.sqrt((dg0[j][critg[j]][:, :7]**2).mean()):.3f}' for j in range(20) if critg[j].any()))

notes = """# NOTES (policy repair, milk carton PickPlace)

## Diagnosis (runs 1-7, 10)
- Arm dynamics identical in target (joint gain ratios agree within 2%); all obs fields identical at step 0 EXCEPT carton position.
- Target adds delta(t) = b + n(t) to observed carton position: b = (+0.015, +0.015, 0) m world frame, n white Gaussian std 3 mm/axis.
  milk_pos_obs = true + delta ; milk_to_eef_pos_obs = true + R(eef_quat)^T delta (same sample; residual 5e-4 = train).
  Offset estimates: matched early steps (0.0148,0.0149,-0.0002); reward-based true distance, all time windows (0.0151,0.0148,-0.0002); constant across episodes/positions/time.
- Train formula: m2e(t) = R(t)^T (milk_pos(t-1) - eef_pos(t)), exact.
- Failures: grasp late/never. Policy servoes the hand on observed m2e; true carton ~2 cm off along gripper y (finger-closing axis): train y at grasp +0.5 cm, target true y 2-4 cm.
- Pathway: offset via m2e columns (W0[:,0:3]) changes joint actions rms 0.25-0.38; via milk_pos columns only 0.04; 3 mm noise 0.05 zero-mean,
  hand jitter same as train (0.84 vs 0.89 mm) -> noise harmless.
- R^T b varies with hand orientation (x from -1.9 to +1.7 cm; yaw range ~125 deg, tilt up to 64 deg) -> constant correction insufficient.

## Fix saved (run 13) -> /work/edited, copy /work/best_1  (W0 eef_quat columns + b0 only)
- b0 -= W0[:,milk_pos]/sd @ b                        (exact)
- R(q)^T b ~ c + G q : analytic first-order expansion of q^T(M_k+lam_k I)q - lam_k at q0 (mean hand quaternion near/holding carton),
  lam_k = -tr(M_k C)/tr(C) (uses |q|=1, zero mean 2nd-order residual). W0[:,eef_quat] -= (W0[:,m2e]/sd_m2e) G sd_q ; b0 -= (W0[:,m2e]/sd_m2e)(c + G mu_q)
- residual offset: 1.2 mm mean / 6 mm max near carton, 0.5 mm mean / 3.1 max grasped.
## Checks (rms joint-action error near carton pre-grasp; ref = original policy on clean / de-biased obs)
- no fix 0.214 | b2 shift 0.141 | b1 mean shift 0.094 | constant b0 0.064 | taylor 0.010 | taylor+unit-norm (saved) 0.007 ; gripper flips 3.6% -> 0.09%
- target states: 0.189 -> 0.007. Step-0 matched check (independent): 0.026 -> 0.0115 (noise floor 0.0097), strength minimum at 1.0, direction 45 deg only.
- mis-estimated offset (20% or 3 mm): 0.03-0.05, graceful.
- Training env: edited policy now mis-calibrated by -b there (action shift 0.21) -> expect train success to drop (inherent).
"""
open('/work/notes.md', 'w').write(notes)
print('notes written')
```