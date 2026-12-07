HYPOTHESIS: unknown

The data loaded fine. Now I compare matched episodes (same seed) between training and target: phase first-steps, success, and the trajectories of key observation fields (carton pose, eef pose, joint positions, gripper) over the first steps where actions should be nearly identical, to see what the environment changes. I'll also check whether the first observation differs (which would indicate a change in initial state/dynamics) and how quickly the trajectories diverge.

```python
seeds_tg = tg['seed']; print(seeds_tg)
lab_tg = lab[lab.file=='target_rollouts.npz'].reset_index(drop=True)
lab_tr = lab[lab.file=='train_rollouts.npz'].reset_index(drop=True)
cols=['seed','label','episode_return','reach','grasp','lift','carry','place','back_off']
m = lab_tg[cols].merge(lab_tr[cols], on='seed', suffixes=('_tg','_tr'))
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
print(m.to_string())
# first obs difference
idx = [int(s) for s in seeds_tg]
o_tr = tr['obs'][idx]; o_tg = tg['obs']
d0 = np.abs(o_tr[:,0,:]-o_tg[:,0,:]).max(0)
print('max |obs0 diff| per field:')
for k,s in OBS_FIELDS.items(): print(k, np.round(d0[s],4))
```