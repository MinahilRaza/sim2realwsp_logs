HYPOTHESIS: unknown, but most target failures never achieve a grasp. Something already goes wrong in the reach/grasp phase, not only during the lift.

Of the 10 failures, 8 never grasp with both arms (seeds 0, 3, 7, 9 and 10 reach no grasp at all). In training the same seeds grasp at about step 40. So the difference shows up early, during reaching. I'll first check whether step-0 observations are identical between matched episodes, which separates an initial-state or observation change from a dynamics change. Then I'll look at how the first actions translate into joint motion. Comparing obs[t+1]-obs[t] against the action will show whether the action-to-motion mapping (gain, sign, offset), the observation, or the pot dynamics differ.

```python
idx = {int(s): int(np.where(tr['seed']==s)[0][0]) for s in seeds_tg}
F = {str(k): None for k in tg['obs_fields']}
print(list(OBS_FIELDS.items())[:30])
O_tr = tr['obs']; O_tg = tg['obs']; A_tr=tr['actions']; A_tg=tg['actions']
d0 = np.array([np.abs(O_tg[e,0]-O_tr[idx[int(s)],0]) for e,s in enumerate(seeds_tg)])
print('max abs diff step0 per field:')
for k,sl in OBS_FIELDS.items():
    print(k, np.round(d0[:,sl].max(),5))
# first action diff
a0 = np.array([np.abs(A_tg[e,0]-A_tr[idx[int(s)],0]) for e,s in enumerate(seeds_tg)])
print('action step0 max diff', a0.max(0).round(4))
```