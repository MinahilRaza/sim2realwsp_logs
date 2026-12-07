HYPOTHESIS: The policy infers the pull phase from a posture direction in input space (eef tilt + joint 0/1/2 swivel) that in training co-varies with pulling; in the target, compliant/latent actuation drifts the posture 9σ along exactly this direction during the turn, flipping the policy into pull mode while the latch is engaged.

The drift direction is remarkably consistent: pairwise cosine 0.994-1.0 across the eight failing episodes (norm ≈ 9 normalised units), 0.6-0.96 for most successful episodes' smaller drifts, and 0.65 with the training pull-phase posture shift — so one direction d̂ captures the confound. I will now test the projection edit W0[:, posture] ← W0[:, posture](I − d̂d̂ᵀ) (making every first-layer unit blind to posture changes along d̂) and partial versions, checking (i) stall actions move toward the training turn pattern [0.83, 0.99, 0.68, 0.82, −0.13, 0.44, 0.1], (ii) training per-phase MAE stays small, and (iii) the actions in the target release/open phases and successful-episode turns change little. I will compare with the quaternion attenuation as the alternative.

```python
def proj_W(W, cols, dvec, strength=1.0):
    Wm = {k: v.copy() for k, v in W.items()}
    dn = dvec / np.linalg.norm(dvec)
    Wc = Wm['W0'][:, cols]
    Wm['W0'][:, cols] = Wc - strength * np.outer(Wc @ dn, dn)
    return Wm
def full_report(Wm, label):
    a_st = policy_act(Wm, Ost)
    line = f'{label:28s} stall: ' + str(a_st.mean(0).round(2))
    for k in ['approach', 'turn', 'release']:
        a = policy_act(Wm, O_tr[pm_tr[k]]); line += f' | tr-{k[:3]} {np.abs(a - base_tr_ph[k]).mean():.3f}'
    sc_mask = pm_tg['turn'] & succ[:, None]
    line += f' | tg-succ-turn {np.abs(policy_act(Wm, O_tg[sc_mask]) - policy_act(W, O_tg[sc_mask])).mean():.3f}'
    line += f' | tg-rel {np.abs(policy_act(Wm, O_tg[pm_tg["release"]]) - base_tg_ph["release"]).mean():.3f}'
    print(line)
print('train turn ref                         ', ref_turn.round(2))
full_report(W, 'original')
for s in [1.0, 0.75, 0.5]:
    full_report(proj_W(W, post_cols, d_fail, s), f'proj all-posture str={s}')
# projection on quats only / on joints only
qcols = list(range(52, 60)); jcols = list(range(14, 35))
d_q = np.zeros(29); d_q[21:] = d_fail[21:]; d_j = np.zeros(29); d_j[:21] = d_fail[:21]
full_report(proj_W(W, post_cols, d_q, 1.0), 'proj quat-part only')
full_report(proj_W(W, post_cols, d_j, 1.0), 'proj joint-part only')
Wm = {k: v.copy() for k, v in W.items()}; Wm['W0'][:, 52:60] *= 0.25
full_report(Wm, 'quats x0.25 (alt)')
```