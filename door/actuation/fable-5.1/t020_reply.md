HYPOTHESIS: The policy infers "pull now" from the arm posture (eef orientation + joint angles) along a specific direction in input space that in training coincides with the pulling motion; in the target, compliant/latent actuation drifts the posture along that same direction during the turn, triggering pull mode while the latch is still engaged.

Global attenuation of the quaternion pathway restores a[1] but yields a hybrid action (a[4] → −1, a[6] → −0.4) rather than the training turn pattern, because the other posture inputs (joint cos/sin/pos) remain out of range. A more targeted alternative is to make the first layer insensitive to the specific posture-drift direction: compute the drift vector d (normalised units, over joint_pos/cos/sin/quat inputs) between the target stall postures and the training turn postures, and remove the component of each W0 row along d̂. Before doing that I must check that the drift direction is consistent across episodes (failing and successful, early and late in the turn) — high pairwise cosine similarity would justify a single projection; if the direction varied across episodes a low-rank projection would not be robust.

```python
post_cols = list(range(14, 35)) + list(range(52, 60))   # joint_pos, cos, sin, eef_quat, eef_quat_site (29 dims)
Xtr_turn = normalize(O_tr[m_tr])[:, post_cols]; mu_ref = Xtr_turn.mean(0)
# per-episode drift vectors at stall (failing eps), and at handle 0.75-1.0 for all target eps
vecs = {}
for e in range(20):
    m = m_tg[e]
    if m.sum() > 0: vecs[e] = normalize(O_tg[e, m])[:, post_cols].mean(0) - mu_ref
late = (O_tg[:, :, 13] > 0.75) & (O_tg[:, :, 13] < 1.0) & (O_tg[:, :, 6] < 0.08)
ref_late = normalize(O_tr[(O_tr[:, :, 13] > 0.75) & (O_tr[:, :, 13] < 1.0) & (O_tr[:, :, 6] < 0.08)])[:, post_cols].mean(0)
vecs_late = {e: normalize(O_tg[e, late[e]])[:, post_cols].mean(0) - ref_late for e in range(20) if late[e].sum() > 0}
def cos(a, b): return a @ b / np.linalg.norm(a) / np.linalg.norm(b)
fails = [e for e in range(20) if fail8[e]]; succs = [e for e in range(20) if succ[e]]
d_fail = np.mean([vecs[e] for e in fails], 0)
print('norm of drift vectors (fail stall):', [round(float(np.linalg.norm(vecs[e])), 1) for e in fails])
print('cos(fail ep drift, mean fail drift):', [round(float(cos(vecs[e], d_fail)), 3) for e in fails])
print('cos(succ ep drift @handle1-1.25, mean fail drift):', [round(float(cos(vecs[e], d_fail)), 2) for e in succs], 'norms', [round(float(np.linalg.norm(vecs[e])), 1) for e in succs])
print('cos(late-turn drift, mean fail drift): fail', [round(float(cos(vecs_late[e], d_fail)), 2) for e in fails], ' succ', [round(float(cos(vecs_late[e], d_fail)), 2) for e in succs])
print('late-turn drift norms: fail', [round(float(np.linalg.norm(vecs_late[e])), 1) for e in fails], ' succ', [round(float(np.linalg.norm(vecs_late[e])), 1) for e in succs])
# training pull-phase posture shift direction relative to turn
pull_shift = normalize(O_tr[pull])[:, post_cols].mean(0) - mu_ref
print('cos(train pull-phase shift, mean fail drift) = %.3f, norm pull shift %.1f, norm fail drift %.1f' % (cos(pull_shift, d_fail), np.linalg.norm(pull_shift), np.linalg.norm(d_fail)))
pnames = [names[i] for i in post_cols]
dn = d_fail / np.linalg.norm(d_fail)
print('drift direction components:'); print([(pnames[i], round(float(dn[i]), 2)) for i in np.argsort(-np.abs(dn))[:14]])
```