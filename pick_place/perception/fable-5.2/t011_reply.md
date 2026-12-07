HYPOTHESIS: The target environment adds delta(t) = constant world-frame offset b ≈ (+0.015, +0.015, 0) m plus white noise (3 mm/axis) to the observed carton position; the policy is steered mainly through the milk_to_eef_pos inputs, where the offset appears as R(t)^T·b, so the hand settles with the real carton ~2 cm off-centre along the finger-closing axis and the grasp fails or is delayed.

The independent step-0 check supports both the diagnosis and the correction: against the original policy on the matched training observation, the action mismatch falls from rms 0.026 with no correction to 0.0115 at strength 1.0, which is essentially the 0.0097 floor expected from the 3 mm noise alone, with the minimum at strength 1.0-1.25 (exactly 1.0 at steps 1 and 2), and among eight offset directions only 45° (the +x,+y diagonal) fits. The geometry shows the mechanism: in training the carton centre sits at y ≈ +0.5 cm (10-90%: -0.2 to +1.4 cm) on the finger-closing axis at grasp, while in target the hand hovers where the observed y is about right but the true y is ~2 cm larger (2-4 cm), so a finger comes down on or beside the 5 cm carton instead of straddling it. Remaining questions before saving: where the linearisation's larger residuals occur (they should be away from grasp-critical states), whether input clipping interferes, how much the 3 mm noise really shakes the hand (compare hand jitter in target and training), and which first-layer units carry the effect and whether the edit restores their pre-activations. I will also add a hidden-layer mean-shift alternative (b1) for comparison.

```python
# 1. where do the larger linearisation residuals occur? (candidate d) -- by phase, training + target orientations
c_d, G_d = taylor(q0, lam)
res_tr = np.linalg.norm(RTb(qa) - (c_d + qa @ G_d.T), axis=1).reshape(E, T) * 1000
qg = OG[:, :, eq].reshape(-1, 4)
res_tg = np.linalg.norm(RTb(qg) - (c_d + qg @ G_d.T), axis=1).reshape(20, T) * 1000
dist_tr = np.linalg.norm(OT[:, :, me], axis=2)
print('residual offset (mm) of candidate (d) by situation, TRAIN states:')
for nm, m in [('hand within 8 cm of carton, not grasped', (dist_tr < 0.08) & ~grasped & (np.arange(T)[None] > 0)), ('grasped', grasped), ('place & released', PH[:, :, 5]),
              ('residual > 5 mm', res_tr > 5)]:
    print(f'   {nm:40s} n={m.sum():6d} mean {res_tr[m].mean():5.2f} p95 {np.percentile(res_tr[m],95):5.2f} max {res_tr[m].max():5.2f}')
big = res_tr > 5
print('   states with residual > 5 mm: fraction', big.mean(), '| of these: grasped', (big & grasped).sum(), ', within 8 cm ungrasped', (big & (dist_tr < 0.08) & ~grasped).sum(),
      ', after success', (big & PH[:, :, 5]).sum(), ', episodes involved', np.unique(np.where(big)[0]).size, ', failed episodes among them', (~tr['success'][np.unique(np.where(big)[0])]).sum())
print('TARGET states: near pre-grasp mean %.2f p95 %.2f max %.2f | grasped mean %.2f max %.2f' % (res_tg[near_g].mean(), np.percentile(res_tg[near_g], 95), res_tg[near_g].max(), res_tg[phg[:, :, 1]].mean(), res_tg[phg[:, :, 1]].max()))

# 2. input clipping in the affected fields
for nm, O_ in [('train', OT), ('target', OG)]:
    xn = (O_.reshape(-1, 64) - mu) / sd
    print(nm, 'max |normalised| m2e', np.abs(xn[:, me]).max(0), 'milk_pos', np.abs(xn[:, mp]).max(0), 'eef_quat', np.abs(xn[:, eq]).max(0), ' any clipped anywhere:', (np.abs(xn) >= 10).mean())

# 3. does the 3 mm noise shake the hand?  high-frequency content of actions and of hand position, matched episodes
def hf(x): return x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]      # second difference
win = slice(5, 60)
for nm, O_, A_ in [('train (matched)', OTm, tr['actions'][idx_tr]), ('target', OG, tg['actions'])]:
    print(f'{nm:16s} rms 2nd-difference: joint actions {np.sqrt((hf(A_[:, win, :7])**2).mean()):.4f}, gripper action {np.sqrt((hf(A_[:, win, 7:])**2).mean()):.4f}, eef_pos {np.sqrt((hf(O_[:, win][:, :, ep])**2).mean())*1000:.3f} mm, joint_pos {np.sqrt((hf(O_[:, win][:, :, OBS_FIELDS["joint_pos"]])**2).mean())*1000:.3f} mrad')

# 4. unit-level picture: first-layer pre-activation shift caused by the offset, before and after the fix
Wd = cands['(d) b0 + W0[eef_quat], taylor+unit-norm']
_, pre0_clean, h0_clean, *_ = policy_forward(W_orig, OT.reshape(-1, 64))
_, pre0_corr, h0_corr, *_ = policy_forward(W_orig, Oc.reshape(-1, 64))
_, pre0_fix, h0_fix, *_ = policy_forward(Wd, Oc.reshape(-1, 64))
m = flat(near) | flat(grasped)
d_before = pre0_corr[m] - pre0_clean[m]; d_after = pre0_fix[m] - pre0_clean[m]
print('\nfirst-layer pre-activation shift from the offset (near/grasped states): rms over units before fix %.4f, after fix %.4f' % (np.sqrt((d_before**2).mean()), np.sqrt((d_after**2).mean())))
print('h0 shift rms: before %.4f after %.4f' % (np.sqrt(((h0_corr[m]-h0_clean[m])**2).mean()), np.sqrt(((h0_fix[m]-h0_clean[m])**2).mean())))
u_rms = np.sqrt((d_before**2).mean(0)); top = np.argsort(-u_rms)[:10]
print('top-10 units by pre-activation shift:', top, '\n  rms shift before', u_rms[top], '\n  rms shift after ', np.sqrt((d_after**2).mean(0))[top])
print('share of squared shift carried by the top 20 / 50 / 100 units:', [float(np.round((np.sort(u_rms**2)[::-1][:k].sum() / (u_rms**2).sum()), 3)) for k in (20, 50, 100)])
A_m2e = W_orig['W0'][:, me] / sd[me]; A_mp = W_orig['W0'][:, mp] / sd[mp]
print('column gain (pre-activation per metre), norm over units: m2e xyz', np.linalg.norm(A_m2e, axis=0), ' milk_pos xyz', np.linalg.norm(A_mp, axis=0))
print('size of the W0 edit: |dW0[:,eef_quat]| / |W0[:,eef_quat]| per column:', np.linalg.norm(Wd['W0'][:, eq] - W_orig['W0'][:, eq], axis=0) / np.linalg.norm(W_orig['W0'][:, eq], axis=0),
      ' |db0|/|b0| =', np.linalg.norm(Wd['b0'] - W_orig['b0']) / np.linalg.norm(W_orig['b0']))
```