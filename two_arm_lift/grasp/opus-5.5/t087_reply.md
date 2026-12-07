HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. This usually costs little, but in some episodes it pulls the grip site off the handle or loads an off-centre grasp, and those episodes fail.

Two findings from the last run change the picture. First, all 24 hover episodes have positive yaw (19°-58°), so hover is a yaw-determined approach mode. Unit 17's yaw code (separation from active approach 2.78) does mark that mode, and the two-term edit's gating is less arbitrary than I feared. Second, the original policy is "late" in 84% of modelled episodes, yet the target seed list suggests lateness is rarely fatal. The 10 successes are exactly seeds 0-9, which points to first-in-seed-order selection. If the 10 failures are likewise the first 10, then only 10 of seeds 0-79 failed, and the original target success is about 87%, with only about 6 failures caused by the environment change. If so, early-high closes (retries seldom recover) may cost more than lateness does. I will check this from the labels: train success on seeds 0-79, and how severe the real finger lag is at the moment the pot starts to rise in each target episode, failures versus successes. If failures show a much larger gap at pot rise than successes, the fix should target severe lateness and keep early closes near zero, which may favour a smaller amplitude.

```python
import pandas as pd
lab = pd.read_csv('/data/rollout_labels.csv'); print(lab.columns.tolist()); print(lab.groupby('file')['label'].value_counts())
tr = lab[lab.file.str.contains('train')].set_index('seed')
print('train success seeds 0-79:', (tr.loc[0:79,'label']=='success').mean().round(3), ' seeds 80-99:', (tr.loc[80:99,'label']=='success').mean().round(3))
print('train failures seeds 0-79:', sorted(tr.index[(tr.label!='success')&(tr.index<80)].tolist()))
dtg = np.load('/data/target_rollouts.npz'); Ot = dtg['obs']; seeds_t = dtg['seed']; succ_t = dtg['success']
print('seed | tgt succ | train succ | t_rise | gap@rise | t_closed(gap<.03) - t_rise | d0@rise | max gap 5..20 steps after rise | final pot z rise')
for e in range(20):
    o = Ot[e]; z0 = o[0,2]; tr_ = np.where(o[:,2]-z0 > 0.003)[0]; t_r = tr_[0] if len(tr_) else -1
    g = o[:,65]-o[:,66]; tcl = np.where((g<0.03)&(np.arange(500)>5))[0]; tcl = tcl[0] if len(tcl) else -1
    print(seeds_t[e], succ_t[e], tr.loc[int(seeds_t[e]),'label'][:4], t_r, g[t_r].round(3) if t_r>=0 else None, (tcl-t_r) if t_r>=0 else None,
          np.linalg.norm(o[t_r,13:16]).round(3) if t_r>=0 else None, g[t_r+5:t_r+20].max().round(3) if t_r>=0 else None, (o[-1,2]-z0).round(3))
```