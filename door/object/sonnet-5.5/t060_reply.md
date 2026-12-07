HYPOTHESIS: The remaining weakness is a re-engagement lapse near the latch: the eef slides from about 3 cm to 5.6 cm from the handle at q about 1.0-1.07 and the push collapses. The gripper command also chatters between open and closed in the target, which may contribute to the slide-off.

The timelines show the failure cycle in the stalled episodes. The policy turns the handle steadily to about 1.07 rad at 0.6-1.0 push strength with the eef 3 cm away. Then the eef slides to 5.6 cm, engagement drops from 13 to 8-10, the push collapses to about 0.1 or below, the handle springs back from about 1.07 to 0.03, and the cycle restarts. The edit lifts that plateau-phase push from 0.3 to 1.14 and from 0.12 to 0.92 (t=156 and t=168 of episode 3), and the pre-plateau push from about 0.7 to about 1.45. Approach states beyond 10 cm are unchanged (|ΔA| 0.022, the same as training), while retreat states at 7-10 cm, where the target's engagement coordinate averages 5.8 against 1.0 in training, get a push of +0.43 that helps re-engage. A new concern is the gripper channel, which my edit does not touch: the target gripper command swings between about -1.2 and +1.0 during contact (episode 3: -1.17, +0.5, -0.95, -1.04). I'll quantify the gripper command's chatter and its mean in turn and pull phases, target versus training, and check whether finger closure goes with larger eef-to-handle distance in the target turn phase. If it does, the gripper row needs its own look.

```python
import numpy as np, pandas as pd
def gstats(O,A,M,tag):
    g=A[...,7]; dg=np.zeros_like(g); dg[:,1:]=np.abs(g[:,1:]-g[:,:-1])
    d_=np.linalg.norm(O[...,10:13],axis=-1); f0=O[...,60]
    k=M
    c=np.corrcoef(f0[k],d_[k])[0,1]
    return dict(env=tag, n=int(k.sum()), grip_mean=g[k].mean(), grip_std=g[k].std(), chatter_mean_abs_diff=dg[k].mean(), frac_grip_gt0p5=(g[k]>0.5).mean(), frac_grip_lt_m0p5=(g[k]<-0.5).mean(),
                finger0_mean=f0[k].mean(), dist_mean=d_[k].mean(), corr_finger0_dist=c)
rows=[gstats(O_tr,A_tr,Mtr['turn'],'TR turn'),gstats(O_tg,A_tg,Mtg['turn'],'TG turn'),
      gstats(O_tr,A_tr,Mtr['pull']&(O_tr[...,6]<0.3),'TR pull(<0.3)'),gstats(O_tg,A_tg,Mtg['pull']&(O_tg[...,6]<0.3),'TG pull(<0.3)')]
pd.set_option('display.width',250); pd.set_option('display.max_columns',20)
print(pd.DataFrame(rows).set_index('env').round(3).to_string())
# is the gripper command a function of the engagement coordinate / distance? TG vs TR binned by distance (turn phase)
print('\ngrip cmd (policy output) by distance bin in turn phase')
for lo,hi in [(0,0.02),(0.02,0.03),(0.03,0.04),(0.04,0.05),(0.05,0.07),(0.07,0.1)]:
    kt=Mtr['turn']&(d_tr>=lo)&(d_tr<hi); kg=Mtg['turn']&(d_tg>=lo)&(d_tg<hi)
    print(f'{lo:.2f}-{hi:.2f}  TR n={int(kt.sum()):4d} grip mean {A_tr[...,7][kt].mean():5.2f} std {A_tr[...,7][kt].std():4.2f} | TG n={int(kg.sum()):4d} grip mean {A_tg[...,7][kg].mean() if kg.any() else np.nan:5.2f} std {A_tg[...,7][kg].std() if kg.any() else np.nan:4.2f}')
# how the arm (edit) vs. orig affect grip cmd: unchanged by construction; also check dependence of grip cmd on the engagement coordinate in TG
k=Mtg['turn']; print('TG corr(grip cmd, proj) in turn phase', np.corrcoef(A_tg[...,7][k], sp_all[k])[0,1].round(3), ' TR', np.corrcoef(A_tr[...,7][Mtr['turn']], sp_tr_all[Mtr['turn']])[0,1].round(3))
```