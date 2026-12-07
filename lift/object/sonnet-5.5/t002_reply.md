HYPOTHESIS: unknown

The target success rate (85%, 17/20) is only slightly below the matched training episodes (95%), but the mean return is lower (366 vs 402). So the failure may be about timing or about which phase goes wrong, not simply a lower success rate. Next I'll compare the matched episodes one by one (success, return, time to first lift), look at the reward trajectories, and test which observation channels differ systematically between the environments.

```python
import numpy as np, pandas as pd
lab = pd.read_csv('/data/rollout_labels.csv'); print(lab.head(3)); print(lab.groupby('file').label.value_counts())
o_tr, o_tg = tr['obs'], tg['obs']
a_tr, a_tg = tr['actions'], tg['actions']
r_tr, r_tg = tr['rewards'], tg['rewards']
s_tr, s_tg = tr['is_success'], tg['is_success']
print('seeds match', (tr['seed'][:20]==tg['seed']).all())
def first_lift(s):
    return np.array([np.argmax(x) if x.any() else -1 for x in s])
fl_tr = first_lift(s_tr[:20]); fl_tg = first_lift(s_tg)
df = pd.DataFrame(dict(tr_succ=tr['success'][:20], tg_succ=tg['success'], tr_ret=tr['episode_return'][:20].round(1), tg_ret=tg['episode_return'].round(1), tr_fl=fl_tr, tg_fl=fl_tg,
                       tr_frac=s_tr[:20].mean(1).round(2), tg_frac=s_tg.mean(1).round(2)))
print(df)
# first-step obs identical?
print('step0 obs diff', np.abs(o_tr[:20,0]-o_tg[:,0]).max())
# mean abs diff by obs field over time windows
for name, sl in OBS_FIELDS.items():
    d = [np.abs(o_tr[:20,t0:t1,sl]-o_tg[:,t0:t1,sl]).mean() for t0,t1 in [(0,1),(1,5),(5,20),(20,100),(100,500)]]
    print(name, np.round(d,4))
```