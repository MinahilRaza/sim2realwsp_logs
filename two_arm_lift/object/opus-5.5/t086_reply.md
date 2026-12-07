HYPOTHESIS: The target pot is about 20% larger and heavier, with handles 2.8 cm higher and 1.4 cm further out. Starting only about 5.3 cm above the bar instead of 8.1 cm, the policy's roughly straight approach path reaches bar height while still about 5 cm inward. Its inner finger hits the rim and wedges, and on top of that the hold height is marginal.

The surrogate shows that the approach geometry is the main difference. In the target, the gripper first comes within 2.5 cm of bar height at a median 5.1 cm inward of the bar, versus 1.6 cm in training. Only 11% (r0) and 23% (r1) of target starts cross outside -2.5 cm, versus 69% and 53% in training. E1 (perceived vertical translation) leaves this unchanged (-5.1/-4.9 cm), so it can only help the hold. Before choosing the approach fix, I want to know how the 10 recorded target failures split: never grasping, grasping but failing to lift, or lifting but ending below 10 cm. That tells me how much weight to put on the approach versus the hold. I'll tabulate phases, grasp duty, and final and maximum pot-bottom heights for the target episodes and the matched training episodes.

```python
import pandas as pd
def ep_table(D, Oarr, idxs):
    rows_ = []
    for e in idxs:
        ph_ = D['phases'][e]; pf_ = D['phase_first_step'][e]
        bot = Oarr[e, :, 2] - Oarr[e, 0, 2]   # pot centre rise (proxy for bottom rise)
        g0_ = ph_[:, 2].mean(); g1_ = ph_[:, 3].mean(); both_ = (ph_[:, 2] & ph_[:, 3]).mean()
        rows_.append(dict(seed=int(D['seed'][e]), succ=int(D['success'][e]), ret=round(float(D['episode_return'][e]),1),
                          r0=pf_[0], r1=pf_[1], g0=pf_[2], g1=pf_[3], lift=pf_[4], sc=pf_[5],
                          g0duty=round(g0_,2), g1duty=round(g1_,2), both=round(both_,2),
                          rise_end=round(100*bot[-1],1), rise_max=round(100*bot.max(),1), rise_med_last100=round(100*np.median(bot[-100:]),1)))
    return pd.DataFrame(rows_)
dtg = ep_table(tg, Otg, range(20))
dtr = ep_table(tr, Otr, list(tg['seed']))
pd.set_option('display.width', 250)
print(dtg.to_string()); print(dtr[['seed','succ','g0','g1','lift','sc','both','rise_end','rise_med_last100']].to_string())
```