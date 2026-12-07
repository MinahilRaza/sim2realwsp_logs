HYPOTHESIS: the gripper is sometimes closed too early (3 cm above the cube centre) in the target, which causes missed or delayed grasps. This is not explained by the +3.5 mm shifts in the cube-z and gripper-to-cube-z readings, because correcting them changes a_grip by only 0.035.

On average the hand-to-cube-top distance at closing is identical (-0.0155 m in both), but the target scatter is larger, and eps 2, 6, 16 and 18 close at 2.8-3.2 cm above the cube centre. I need to know whether early closing is more frequent in the target than in training, using all 100 training episodes against the 20 target ones. I'll also tabulate the outcome per closing height and the lifted-step fraction, to see how much each failure type (early close vs hold collapse) contributes.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
thr = 0.022
for nm,C in [('train(100)',C_tr),('target(20)',C_tg)]:
    early = C[:,2]>thr
    print(nm,'frac early close (center-dist>%.3f): %.3f (%d/%d)'%(thr, early.mean(), early.sum(), len(C)))
# outcomes by early/late closing in train
succ_tr = tr['success']; succ_tg = tg['success']
e_tr = C_tr[:,0].astype(int); early_tr = C_tr[:,2]>thr
print('train: success rate early %.2f (n=%d), non-early %.2f (n=%d)'%(succ_tr[e_tr[early_tr]].mean(), early_tr.sum(), succ_tr[e_tr[~early_tr]].mean(), (~early_tr).sum()))
e_tg = C_tg[:,0].astype(int); early_tg = C_tg[:,2]>thr
print('target: success rate early %.2f (n=%d), non-early %.2f (n=%d)'%(succ_tg[e_tg[early_tg]].mean(), early_tg.sum(), succ_tg[e_tg[~early_tg]].mean(), (~early_tg).sum()))
# first-lift time and lifted fraction by early/non-early
fl_all_tr = np.array([np.argmax(x) if x.any() else -1 for x in s_tr]); fl_all_tg = np.array([np.argmax(x) if x.any() else -1 for x in s_tg])
print('train first-lift time early:', fl_all_tr[e_tr[early_tr]], ' non-early median', np.median(fl_all_tr[e_tr[~early_tr]]))
print('target first-lift time early:', fl_all_tg[e_tg[early_tg]], ' non-early:', fl_all_tg[e_tg[~early_tg]])
# distribution of frac lifted in train vs target among all
ft_tr = s_tr.mean(1); ft_tg = s_tg.mean(1)
print('train frac lifted: <0.7: %d/100 ; 0.7-0.75: %d ; >0.75: %d'%((ft_tr<0.7).sum(), ((ft_tr>=0.7)&(ft_tr<0.75)).sum(), (ft_tr>=0.75).sum()))
print('target frac lifted: <0.7: %d/20 ; 0.7-0.75: %d ; >0.75: %d'%((ft_tg<0.7).sum(), ((ft_tg>=0.7)&(ft_tg<0.75)).sum(), (ft_tg>=0.75).sum()))
# among episodes lifted by t<=130, fraction of steps after t=200 where cz<=0.84 (hold collapse)
def collapse(o,s):
    r=[]
    for e in range(len(o)):
        if s[e].any() and np.argmax(s[e])<=130:
            r.append((~s[e,200:]).mean())
        else: r.append(np.nan)
    return np.array(r)
cl_tr=collapse(o_tr,s_tr); cl_tg=collapse(o_tg,s_tg)
print('hold collapse frac (t>=200 not lifted | lifted by 130): train mean %.3f, frac eps >0.1: %.3f ; target mean %.3f, frac eps>0.1: %.3f'%(np.nanmean(cl_tr), np.nanmean(cl_tr[~np.isnan(cl_tr)]>0.1), np.nanmean(cl_tg), np.nanmean(cl_tg[~np.isnan(cl_tg)]>0.1)))
print('target per-ep collapse', cl_tg.round(2))
```