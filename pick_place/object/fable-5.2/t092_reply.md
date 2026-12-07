HYPOTHESIS: The target carton is shorter (top about 5.7 cm above its origin instead of 7.5 cm), so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its top edge; a fix must stop that narrowing without stopping the finger motion that drives the dive.

Over the longer horizon the model shows a serious problem with every depth-only gate: only 61–70% of approaches ever release under C3, and 64–75% even when the release depth is moved up to 0.9 cm. The rest stall or lift away, because holding the fingers fully open removes the closing motion that the policy's dive depends on. When the gate does release, fully open fingers need 6–8 steps to narrow to 21–27 mm while the hand dives 3–4 mm per step, so the palm reaches the carton top before the fingers touch in 80–100% of cases. So a depth-only gate cannot serve both narrow and wide touch gaps, and C3 is probably not good enough.

The condition that actually matters is joint: the fingers must not be narrower than the carton while the pads are above the safe depth. I will therefore test a two-condition interlock that blocks closing only when the site is too shallow and the half-gap is already below a safe width, slightly wider than the widest recorded touch gap and scaled with carton size. Above that width the policy's own pre-closing and dithering, and hence its dive, stay intact. This needs a second low-importance first-layer unit for the finger-width reading, so first I check which unit is cheapest to reuse and how the training carton's grasp half-gaps compare, to set the width scaling. Then I will build it and score it in the same model against C3.

```python
print(type(imp0), getattr(imp0,'shape',None), type(imp0max), getattr(imp0max,'shape',None))
ord0=np.argsort(imp0); print('least important h0 units (mean-ablation rms effect on outputs):',[(int(u),round(float(imp0[u]),4)) for u in ord0[:8]])
print('their max effect:',[(int(u),round(float(imp0max[u]),3)) for u in ord0[:8]])
print('m0 (mean act) of candidates:',[(int(u),round(float(m0[u]),3)) for u in ord0[:5]])
# half-gap in stable lifted grasp: train vs target (matched seeds) -> width scaling
def f_lift(d,e):
    o=d['obs'][e].astype(np.float64); g=np.roll(d['phases'][e][:,1],1)&np.roll(d['phases'][e][:,2],1); f=0.5*(o[:,60]-o[:,61])
    return f[g].mean()*1000 if g.sum()>5 else np.nan
ftr=np.array([f_lift(tr,e) for e in range(100)]); ftg=np.array([f_lift(tg,e) for e in range(20)])
print('train  lifted half-gap mm: min %.1f p10 %.1f med %.1f p90 %.1f max %.1f'%(np.nanmin(ftr),np.nanpercentile(ftr,10),np.nanmedian(ftr),np.nanpercentile(ftr,90),np.nanmax(ftr)))
print('target lifted half-gap mm: min %.1f med %.1f max %.1f (n=%d)'%(np.nanmin(ftg),np.nanmedian(ftg),np.nanmax(ftg),np.isfinite(ftg).sum()))
sd_=np.array([int(s) for s in tg['seed']]); pairs=[(ftr[s],ftg[i]) for i,s in enumerate(sd_) if np.isfinite(ftr[s]) and np.isfinite(ftg[i])]
pa=np.array(pairs); print('matched seeds target/train half-gap ratio: median %.3f, range %.3f-%.3f (n=%d) | height ratio %.3f'%(np.median(pa[:,1]/pa[:,0]),(pa[:,1]/pa[:,0]).min(),(pa[:,1]/pa[:,0]).max(),len(pa),(MZ_T-0.8)/(np.median(tr['obs'][:,5,9])-0.8)))
# first-touch half-gap in train (fm-1) and target
ft_tr=np.array([0.5*(tr['obs'][e][first_move(tr,e)-1,60]-tr['obs'][e][first_move(tr,e)-1,61])*1000 for e in range(100)])
print('train first-touch half-gap mm: p10 %.1f med %.1f p90 %.1f max %.1f | target: med %.1f max %.1f'%(np.percentile(ft_tr,10),np.median(ft_tr),np.percentile(ft_tr,90),ft_tr.max(),ft_tab.f_touch_mm.median(),ft_tab.f_touch_mm.max()))
print('normalisation of finger inputs: mean',mean[60:62],'std',stdv[60:62],'clip',NORM.get('clip_obs',None) if isinstance(NORM,dict) else NORM)
# which unreleased cases under C3: hover or lift-away?  (final depth trend)
dfc,roc,depc=EV[('tg','C3 d0=.011')]
for i,r in dfc.iterrows():
    if not r.released: print('C3 unreleased: target ep %d seed %d succ %s | depth every 6 steps:'%(r.ep,tg['seed'][int(r.ep)],bool(tg['success'][int(r.ep)])),' '.join('%5.1f'%v for v in depc[i,::6]))
```