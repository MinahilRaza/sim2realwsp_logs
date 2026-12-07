HYPOTHESIS: The carton is about 3.6 cm shorter. The policy's approach is tuned to the training carton's top (descent and close timing from proprioception and dynamics), so in about half of target initial states the fingers first close above the shorter carton's top.

The full surrogate failed because of my contact parameters, not the dynamics. At a 22.5 mm crossing width, the simulated grip depth (median 4.6 cm) exceeds my 5 cm cap in about 45% of training episodes. The real fingers stop at about 24–25 mm on contact, and the real hand cannot go deeper than its palm allows. Horizontal offsets agree well (median 9.6 vs 7.8 mm). I will set the contact width to 25 mm, as observed in recorded finger traces where the fingers stall at about 24–25 mm. I will accept any grasp at least 0.8 cm below the top (deeper descents would be stopped by the palm in reality) and allow a 2.5 cm horizontal offset. Then I will revalidate with the original weights. Predicted training success should come out near the recorded 86% and predicted target success clearly lower, with reasonable per-seed agreement on the 20 target seeds. If so, the full surrogate can rank fixes; otherwise I will rank them with the validated first-close metric only.

```python
def run_full(Wc, geom, O=None, Aa=None, **kw):
    if geom=='train': return full_surrogate(Wc,Oo if O is None else O,Oa if Aa is None else Aa,0.081,fc=0.025,dmax=0.15,**kw)
    else:
        if O is None: return full_surrogate(Wc,Oo,Oa,0.062,dz_milk=-0.0185,fc=0.025,dmax=0.115,**kw)
        return full_surrogate(Wc,O,Aa,0.062,fc=0.025,dmax=0.115,**kw)
def hd_patch():
    pass
inf_tr=run_full(Worig,'train')
print('TRAIN geom: pred success',inf_tr['succ'].mean(),' rec',tr['success'].mean(),' agree',(inf_tr['succ']==tr['success']).mean(),' grasp frac',(inf_tr['grasp_step']>0).mean(),
      ' grasp depth median',np.nanmedian(inf_tr['grasp_depth']).round(4),' misses mean',inf_tr['n_miss'].mean())
inf_tg20=run_full(Worig,'target',To,Ta)
print('TARGET 20: pred',inf_tg20['succ'].astype(int),'\n           rec ',tg['success'].astype(int),' agree',(inf_tg20['succ']==tg['success']).mean())
inf_tgT=run_full(Worig,'target')
print('TARGET geom 100: pred success',inf_tgT['succ'].mean(),' grasp frac',(inf_tgT['grasp_step']>0).mean(),' misses mean',inf_tgT['n_miss'].mean(), ' first-attempt grasp frac',((inf_tgT['grasp_step']>0)&(inf_tgT['n_miss']==0)).mean())
# where do train-geometry failures end?
f=~inf_tr['succ']; print('train-geom failures final carton pos (first 10):',inf_tr['final_mp'][f][:10].round(3).tolist())
```