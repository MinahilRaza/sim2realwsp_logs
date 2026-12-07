HYPOTHESIS: Because the target arm responds late and more weakly, the policy ends up in a stalled handle-turning state (handle ≈1.1 rad, latch still engaged) where its own state-dependent output drops the effort on joints 0/1 (a[1]≈0 instead of ≈0.9 in training at the same handle angle), so the latch never releases.

In target ep 2 the handle turns ~30% slower than in training, then stalls at 1.09 rad from step ~240 on; at the stall the policy outputs a[0]≈0.4-0.6 and a[1]≈0 (slowly decreasing), while in the matched training episode at the same handle angle (1.04 rad, step 140) it outputs a[0]=1.0 and a[1]=0.9 and the handle keeps turning until the latch releases near 1.3-1.4 rad. So the failure is not simply a hard force limit (actions are not saturated on joints 0/1); the policy itself backs off. I will now compare, across all episodes, the observations in the "handle 1.0-1.2 rad, hinge<0.06" phase between training and target, and in which fields (eef_pos, joint_pos, handle_to_eef, gripper) they differ most in normalised units, then run counterfactual forward passes swapping individual fields to see which drive the a[0]/a[1] drop.

```python
W = current_weights()
def phase_mask(O, lo=1.0, hi=1.25):
    return (O[:, :, 13] > lo) & (O[:, :, 13] < hi) & (O[:, :, 6] < 0.08)
# latch release handle angle in training successes: handle angle when hinge first exceeds 0.08
rel = []
for e in range(100):
    h = O_tr[e, :, 6]
    if (h > 0.08).any():
        t = np.argmax(h > 0.08); rel.append(O_tr[e, t, 13])
print('train: handle angle when hinge first > 0.08: mean %.3f min %.3f max %.3f (n=%d)' % (np.mean(rel), np.min(rel), np.max(rel), len(rel)))
m_tr = phase_mask(O_tr); m_tg = phase_mask(O_tg)
print('n obs in phase: train', m_tr.sum(), 'target', m_tg.sum())
Xtr = normalize(O_tr[m_tr]); Xtg = normalize(O_tg[m_tg])
Atr_ph = A_tr[m_tr]; Atg_ph = A_tg[m_tg]
print('mean actions in phase train:', Atr_ph.mean(0).round(2))
print('mean actions in phase target:', Atg_ph.mean(0).round(2))
diff = Xtg.mean(0) - Xtr.mean(0)
order = np.argsort(-np.abs(diff))
names = []
for k, s in OBS_FIELDS.items():
    for i in range(s.start, s.stop): names.append(f'{k}[{i-s.start}]')
print('largest normalized mean differences (target - train) in phase:')
for i in order[:20]:
    print(f'{names[i]:22s} diff {diff[i]:+.2f}  train {Xtr[:, i].mean():+.2f}±{Xtr[:, i].std():.2f}  target {Xtg[:, i].mean():+.2f}±{Xtg[:, i].std():.2f}  raw tr {O_tr[m_tr][:, i].mean():+.4f} tg {O_tg[m_tg][:, i].mean():+.4f}')
```