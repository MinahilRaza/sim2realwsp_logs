HYPOTHESIS: The policy's phase logic (keep turning vs. pull/hold) reads the arm posture and eef/handle positions, not the hinge/handle angles; in the target the posture drifts ~9σ along the pulling direction during the turn (compliant/latent actuation), so the policy pulls while the latch is still engaged.

The counterfactuals show hinge_qpos and handle_qpos have almost no influence on a[1] (setting hinge to 0.04 in the open phase changes a[1] by only +0.08), whereas restoring a turn-phase posture raises a[1] to +0.77 and restoring turn-phase positions to +0.55. So simply blinding the policy to posture would weaken its legitimate "door open → stop pushing/hold" response (a[1] rose to +0.15…+0.4 in the open phase). A cleaner cause-level edit is to re-route that cue: remove the first layer's sensitivity along the posture-drift direction d̂ and give each unit an equivalent hinge_qpos weight, so the "open" signal comes from the real hinge angle. To design this I now measure how the posture coordinate s = d̂·(x_post − μ) relates to hinge_qpos (and handle angle) across training phases: if s is roughly linear in the hinge over the release/open range, a per-unit substitution W0[k, hinge] += (w_k·d̂)·(Δs/Δz_hinge) is justified.

```python
Xall_tr = normalize(O_tr.reshape(-1, 64)); dn = d_fail / np.linalg.norm(d_fail)
s_tr = (Xall_tr[:, post_cols] - mu_ref) @ dn
hinge_tr = O_tr[:, :, 6].ravel(); handle_tr = O_tr[:, :, 13].ravel(); dist_tr = np.linalg.norm(O_tr[:, :, 10:13], axis=-1).ravel()
zh = Xall_tr[:, 6]
print('hinge normalisation: mean %.4f sd %.4f' % (NORM['obs_mean'][6], np.sqrt(NORM['obs_var'][6])))
bins = [('approach d>0.05', dist_tr > 0.05), ('turn h<0.3', (dist_tr <= 0.05) & (handle_tr < 0.3) & (hinge_tr < 0.08)), ('turn 0.3-0.7', (handle_tr >= 0.3) & (handle_tr < 0.7) & (hinge_tr < 0.08)),
        ('turn 0.7-1.0', (handle_tr >= 0.7) & (handle_tr < 1.0) & (hinge_tr < 0.08)), ('turn 1.0-1.25', (handle_tr >= 1.0) & (handle_tr < 1.25) & (hinge_tr < 0.08)),
        ('rel hinge .08-.15', (hinge_tr >= 0.08) & (hinge_tr < 0.15)), ('rel hinge .15-.3', (hinge_tr >= 0.15) & (hinge_tr < 0.3)), ('open .3-.38', (hinge_tr >= 0.3) & (hinge_tr < 0.38)), ('open >.38', hinge_tr >= 0.38)]
print(f'{"phase":20s} n      s mean  s sd   hinge z mean  hinge raw  handle raw')
for nm, m in bins:
    print(f'{nm:20s} {m.sum():6d} {s_tr[m].mean():+.2f} {s_tr[m].std():.2f}  {zh[m].mean():+.2f}  {hinge_tr[m].mean():.3f}  {handle_tr[m].mean():.2f}')
# same for target
Xall_tg = normalize(O_tg.reshape(-1, 64)); s_tg = (Xall_tg[:, post_cols] - mu_ref) @ dn
hinge_tg = O_tg[:, :, 6].ravel(); handle_tg = O_tg[:, :, 13].ravel()
print('target stall (handle 1-1.25, hinge<.08): s mean %.2f, hinge z %.2f' % (s_tg[m_tg.ravel()].mean(), Xall_tg[m_tg.ravel(), 6].mean()))
print('target open >.3: s mean %.2f' % s_tg[hinge_tg > 0.3].mean(), ' target rel .08-.3: s mean %.2f' % s_tg[(hinge_tg > 0.08) & (hinge_tg < 0.3)].mean())
# correlation s vs hinge z over release+open
mro = hinge_tr > 0.08
print('corr(s, hinge z) release+open: %.3f ; slope %.3f' % (np.corrcoef(s_tr[mro], zh[mro])[0, 1], np.polyfit(zh[mro], s_tr[mro], 1)[0]))
```