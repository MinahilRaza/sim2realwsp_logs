Run 41 shows the b2[7] bias gives a clean lead: +0.5 moves robot0's close onset a median of 5 steps earlier in the target and 6 in training (p90 up to 20 steps). It also removes the hold-phase open commands. However, the onset now happens farther from the handle (median d0 0.047 m instead of 0.034 m). My "premature" metric was flawed: it counted post-grasp steps where the grip site sits more than 6 cm from the handle centre, so its 60% baseline is meaningless and I will restrict it to the pre-grasp approach.

Next I quantify F2, the perception fix. I will look at the input statistics of robot0's finger velocity, then estimate a physical "lift drive" by regressing the one-step grip-site displacement on the joint actions. Then I will measure how scaling W0 columns 67-68 changes both arms' drive in the target's finger-closing window and in training. F2 is supported if k ≈ 1.9 reduces robot0's lift/pull drive while its fingers close, without large changes to robot1 or to the hold phase.

```python
obs_tr, act_tr, ph_tr = tr['obs'], tr['actions'], tr['phases']; obs_tg, act_tg, ph_tg = tg['obs'], tg['actions'], tg['phases']
mu, var = NORM['obs_mean'], NORM['obs_var']; print('norm cols 65-68 mean', mu[65:69].round(4), 'std', np.sqrt(var[65:69]).round(4), 'clip', NORM['clip_obs'])
# finger velocity during free closing (gap decreasing), train vs target
def gap(o): return o[...,65]-o[...,66]
for nm,o in [('train',obs_tr),('target',obs_tg)]:
    v = o[...,67]-o[...,68]; g=gap(o); closing = (v< -0.02)&(g>0.035)
    print(nm,'closing gap-vel median', np.median(v[closing]).round(4), 'p10', np.percentile(v[closing],10).round(4), 'n', closing.sum(), '| per-finger qvel67 median', np.median(o[...,67][closing]).round(4))
# regression of one-step eef displacement on arm action (robot0), training data, steps 20-150
X=[];Y=[]
for e in range(100):
    for t in range(20,150):
        X.append(act_tr[e,t,0:7]); Y.append(obs_tr[e,t+1,54:57]-obs_tr[e,t,54:57])
X=np.array(X);Y=np.array(Y); A0,res,_,_=np.linalg.lstsq(np.c_[X,np.ones(len(X))],Y,rcond=None)
pred=np.c_[X,np.ones(len(X))]@A0; print('robot0 eef-disp R2 per axis', (1-((Y-pred)**2).sum(0)/((Y-Y.mean(0))**2).sum(0)).round(3))
X=[];Y=[]
for e in range(100):
    for t in range(20,150):
        X.append(act_tr[e,t,8:15]); Y.append(obs_tr[e,t+1,104:107]-obs_tr[e,t,104:107])
X=np.array(X);Y=np.array(Y); A1,_,_,_=np.linalg.lstsq(np.c_[X,np.ones(len(X))],Y,rcond=None)
pred=np.c_[X,np.ones(len(X))]@A1; print('robot1 eef-disp R2 per axis', (1-((Y-pred)**2).sum(0)/((Y-Y.mean(0))**2).sum(0)).round(3))
def drive(pa):  # predicted eef displacement per step (mm) from clipped actions: robot0 (x,y,z), robot1 (x,y,z)
    a=np.clip(pa,-1,1); return a[...,0:7]@A0[:7]*1000, a[...,8:15]@A1[:7]*1000
# closing window in target: from orig onset to first step gap<0.035 or +20 steps
def window_mask(o, on):
    m=np.zeros(o.shape[:2],bool)
    for e in range(o.shape[0]):
        if on[e]<0: continue
        g=gap(o[e]); t1=on[e]+np.argmax(g[on[e]:]<0.035) if (g[on[e]:]<0.035).any() else on[e]+20
        m[e,on[e]:max(t1,on[e]+1)]=True
    return m
mtg=window_mask(obs_tg, base_tg['onset']); mtr=window_mask(obs_tr, base_tr['onset'])
print('window steps target', mtg.sum(), 'train', mtr.sum())
d0o_tg = drive(base_tg['pa']); d0o_tr=drive(base_tr['pa'])
print('orig drive mm/step in window  target r0 z,y:', d0o_tg[0][mtg][:,2].mean().round(3), d0o_tg[0][mtg][:,1].mean().round(3), ' r1 z,y:', d0o_tg[1][mtg][:,2].mean().round(3), d0o_tg[1][mtg][:,1].mean().round(3))
print('orig drive mm/step in window  train  r0 z,y:', d0o_tr[0][mtr][:,2].mean().round(3), d0o_tr[0][mtr][:,1].mean().round(3), ' r1 z,y:', d0o_tr[1][mtr][:,2].mean().round(3), d0o_tr[1][mtr][:,1].mean().round(3))
holdtg = ph_tg[...,2]&ph_tg[...,4]; holdtr=ph_tr[...,2]&ph_tr[...,4]
for k in [1.0,1.5,1.9,2.5]:
    W={kk:v.copy() for kk,v in W_orig.items()}; W['W0'][:,67:69]*=k
    pg=pre_out(W,obs_tg); pt=pre_out(W,obs_tr); dg=drive(pg); dt=drive(pt)
    print(f'k={k}: target window r0 z {dg[0][mtg][:,2].mean():.3f} y {dg[0][mtg][:,1].mean():.3f} | r1 z {dg[1][mtg][:,2].mean():.3f} y {dg[1][mtg][:,1].mean():.3f} | train window r0 z {dt[0][mtr][:,2].mean():.3f} r1 z {dt[1][mtr][:,2].mean():.3f}'
          f' | hold max|da| tg {np.abs(np.clip(pg,-1,1)-np.clip(base_tg["pa"],-1,1))[holdtg].mean():.4f} tr {np.abs(np.clip(pt,-1,1)-np.clip(base_tr["pa"],-1,1))[holdtr].mean():.4f} | a7>0 window tg {np.mean(pg[...,7][mtg]>0):.2f}')
```