HYPOTHESIS: The target gripper ramps about 3x slower in both directions. Closing fingers read as stalled, so the policy lifts before the grasp is made. Opening takes about 20 steps instead of 7, so releases that start late along the path drop the carton outside the compartment.

Run 48 shows intended descent during closing is large but actual descent is small: training intends about -12.5 mm/step and actually moves -1 to -3 mm in total. In the target the original policy already intends about -20 mm/step for 15-20 steps in most episodes. The hand then goes about 4 cm down, which looks bounded by the palm meeting the carton top. Fix A strengthens the intended descent to about -30 mm/step. I then rechecked the low-grip worry against run 45. Every training low-grip episode that actually lifted succeeded (seeds 50, 51, 54, 7). The low-offset failures were cartons that never lifted, probably tipped. So deeper grips under Fix A are probably not harmful by themselves.

The release dead time is the remaining direct effect of the environment. I will quantify the landing margin. I'll compare final carton x/y at step 499 in target versus training successes, and measure how often training release onset lags carry onset by more than about 8 steps. Under the extra 13-step dead time, those are the episodes that would land outside. If late-lag cases are rare (<5%) and normal target landings sit about 4 cm or more inside the edge, release anticipation is a minor gain. If not, it needs its own fix.

```python
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab[lab.file.str.contains('target')][['seed','label','grasp','lift','carry','place','back_off']].to_string())
fin_tg = tg['obs'][:, -1, 7:10]; fin_tr = tr['obs'][:, -1, 7:10]
print('target successes final milk pos:'); 
for e,s in enumerate(seeds_tg):
    if tg['success'][e]: print('  ',s, np.round(fin_tg[e],3))
st = np.array([fin_tr[s] for s in range(100) if tr['success'][s]])
print('train succ final x mean/sd/min', st[:,0].mean().round(3), st[:,0].std().round(3), st[:,0].min().round(3), ' y mean/sd/max', st[:,1].mean().round(3), st[:,1].std().round(3), st[:,1].max().round(3))
lags=[]
for s in range(100):
    r=release_info(tr,s)
    if r is not None and len(r)>1 and r[1] is not None: lags.append(r[1]-r[0])
lags=np.array(lags); print('train release lag after carry onset: n',len(lags),'pct>4',np.mean(lags>4).round(3),'pct>8',np.mean(lags>8).round(3),'pct>12',np.mean(lags>12).round(3), np.percentile(lags,[50,75,90,95]))
```