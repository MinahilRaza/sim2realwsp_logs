HYPOTHESIS: unknown

Target success is 17/20 against 19/20 for the matching training episodes, and mean return is 356 against 402. That is a modest drop, so the difference may be in timing or in some phase of the task rather than outright failure. Next I'll compare matched episodes phase by phase: when the cube is first lifted, how the reach distance evolves, when the gripper closes, and how the observation channels differ. I'll first check whether the initial observations are identical, then where the trajectories diverge.

```python
O_tr, A_tr, R_tr = tr['obs'][:20], tr['actions'][:20], tr['rewards'][:20]
O_tg, A_tg, R_tg = tg['obs'], tg['actions'], tg['rewards']
print('env', tr['env'], tg['env'])
print('init obs max abs diff', np.abs(O_tr[:,0]-O_tg[:,0]).max(axis=0).round(4))
# first lift time
def first_lift(is_s):
    return np.array([np.argmax(r) if r.any() else -1 for r in is_s])
fl_tr = first_lift(tr['is_success'][:20]); fl_tg = first_lift(tg['is_success'])
print('first lift train', fl_tr); print('first lift target', fl_tg)
print('returns train', tr['episode_return'][:20].round(0)); print('returns target', tg['episode_return'].round(0))
# fraction of steps lifted
print('frac lifted tr', tr['is_success'][:20].mean(1).round(2)); print('frac lifted tg', tg['is_success'].mean(1).round(2))
# step-wise mean diff of obs groups
for k,s in OBS_FIELDS.items():
    d = np.abs(O_tr[:,:,s]-O_tg[:,:,s]).mean()
    sc = np.abs(O_tr[:,:,s]).mean()
    print(k, 'mean|diff|', round(d,4), 'mean|tr|', round(sc,4))
```