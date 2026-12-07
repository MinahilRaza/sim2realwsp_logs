HYPOTHESIS: unknown, though grasp0 is often missing in the target failures, so robot0's grasp, or the pot's weight or dynamics, may be affected.

Six of the 10 target failures never achieve grasp0, or achieve it very late. Several successes never reach reach1 but still succeed. Next I will put the matched training episodes beside them: phase first-steps, returns and success. I will also compare basic quantities across the two environments: the pot's initial pose, which should be identical for matched seeds, and the observation statistics at step 0. That will tell me whether the difference shows up at reset (geometry, offsets) or only through dynamics.

```python
names = list(tr['phase_names'])
seeds = tg['seed']
rows=[]
for k,s in enumerate(seeds):
    rows.append([s, tr['success'][s], round(float(tr['episode_return'][s]),1), *tr['phase_first_step'][s], '|', tg['success'][k], round(float(tg['episode_return'][k]),1), *tg['phase_first_step'][k]])
print(pd.DataFrame(rows, columns=['seed','trS','trR']+names+['|','tgS','tgR']+names).to_string())
O_tr = tr['obs']; O_tg = tg['obs']
d0 = O_tg[:,0,:]-O_tr[seeds,0,:]
print('max abs diff obs at step 0 per field:')
for k,v in OBS_FIELDS.items():
    print(k, np.round(np.abs(d0[:,v]).max(),5))
```