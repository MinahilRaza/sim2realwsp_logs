HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers are still 15-25 mm too wide when the arm starts its timed lift (no grasp, carton tipped) and the release finishes ~13 steps late (carton carried past the compartment edge); the lift itself is partly triggered by finger closing speed, so in some target episodes the reversal also comes late and the hand pushes into the carton.

The scan shows that a constant offset is a real trade-off. With the fitted speed, +0.7 leaves 35% of episodes more than 5 mm too wide at the reversal (training reference 17%) while already putting 17% below 60 mm fifteen steps early (reference 9.5%). Raising it to 1.0 fixes the late side (11%) but drives very early closing to 36-38% of episodes, the zone where training shows carton pushing. The cause is the spread between episodes in when the policy's own closing drive ramps up: a uniform shift over-closes the early-drive episodes and under-closes the late-drive ones. A better shape is an offset that is small while the hand is still high and larger in the last ~18 steps of the descent, which is what a time shift of the closing ramp would look like. That needs a signal inside the network that tracks descent progress consistently across episodes, so I will screen the h1 units for ones that switch reliably between about 28 and 14 steps before the reversal, and report their state in hold, late carry and after release so I know what the side effects of using them would be.

```python
ks_prof = [45, 35, 30, 26, 22, 18, 14, 10, 6, 3]
prof = np.zeros((len(eps_v), len(ks_prof), 256), dtype=np.float32)
for i, e in enumerate(eps_v):
    for j, k in enumerate(ks_prof):
        prof[i, j] = H_tr[e, max(int(trev_v[i]) - k, 1)]
early_idx = [0, 1, 2]      # k = 45, 35, 30
late_idx = [6, 7, 8, 9]    # k = 14, 10, 6, 3
m_early = prof[:, early_idx].mean((0, 1)); m_latek = prof[:, late_idx].mean((0, 1))
sg = np.sign(m_latek - m_early)
# consistency: 10th percentile (over episodes) of signed activation at late k, 90th percentile at early k
lo_late = np.quantile((prof[:, late_idx]*sg).reshape(-1, 256), .10, axis=0)
hi_early = np.quantile((prof[:, early_idx]*sg).reshape(-1, 256), .90, axis=0)
sc = lo_late - hi_early
ordp = np.argsort(-sc)
print('descent-progress candidates (signed so that late approach = +). columns: mean signed activation at k =', ks_prof, '| p10 late, p90 early | hold(early) late-carry post-release | W2[7,u]')
for u in ordp[:20]:
    pm = (prof[:, :, u]*sg[u]).mean(0)
    print('%4d %+d | ' % (u, sg[u]) + ' '.join('%+.2f' % x for x in pm) + ' | %+.2f %+.2f | %+.2f %+.2f %+.2f | %+.3f'
          % (lo_late[u], hi_early[u], (S_eh[:, u]*sg[u]).mean(), (S_late_[:, u]*sg[u]).mean(), (S_post[:, u]*sg[u]).mean(), w7row[u]))
```