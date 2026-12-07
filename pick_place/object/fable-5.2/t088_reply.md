HYPOTHESIS: The target carton is shorter (top about 5.7 cm above its origin instead of 7.5 cm), and the policy's timed, height-blind finger closing during the dive therefore meets the carton's top edge instead of its sides, so the carton is pinched, tipped or gripped too high and lost.

Even over 8–20 steps the model's hand height at touch is off by 4–7 mm standard deviation, and it is biased deep in the target, probably because in failures the fingers already rest on the carton top before the carton moves. So the model is only good for rough estimates.

The table does expose a real question about C3. The original policy arrives with partly closed fingers (integrated command between −0.8 and +0.6 at touch), whereas the gate holds them fully open until 1.6–1.8 cm below the top. From fully open, the finger model says 5–8 steps are needed to narrow to the recorded touch half-gaps (21–33 mm), and the hand keeps descending in that time. If the descent is a few millimetres per step, the touch could land deeper than any recorded success (3.0 cm), where the palm may meet the carton top.

To settle this from the recordings themselves, I will print a step-by-step timeline of the last 14 steps before first touch for the target episodes: depth below the top, descent per step, integrated gripper command, finger half-gap and command sign. I will also look for a hard limit in grip-site depth below the top across both environments. If the recorded descent is under about 2 mm per step, C3's release depth is fine; if it is 3–4 mm per step, the release should come earlier.

```python
def timeline_tab(d,e,n=14):
    o=d['obs'][e].astype(np.float64); fm=first_move(d,e); a7=d['actions'][e][:,7]
    cc=recon_c(a7.astype(np.float64)); top=0.8+TOP_RATIO*(o[5,9]-0.8)
    t=np.arange(fm-n,fm+3)
    dep=(top-o[t,51])*100; f=0.5*(o[t,60]-o[t,61])*1000
    return t,dep,cc[t],f,np.sign(a7[t])
for e in np.argsort(~tg['success'].astype(bool)):
    t,dep,cc_,f,s=timeline_tab(tg,e)
    print('seed %2d %s fm=%d'%(tg['seed'][e],'SUCC' if tg['success'][e] else 'FAIL',first_move(tg,e)))
    print('   depth cm :',' '.join('%5.1f'%v for v in dep))
    print('   c before :',' '.join('%5.1f'%v for v in cc_))
    print('   halfgap  :',' '.join('%5.1f'%v for v in f))
    print('   cmd sign :',' '.join('%5s'%('+' if v>0 else '-') for v in s))
# descent rate during the free dive: mm/step over the 6 steps ending 2 steps before first move
for d,nm_d in ((tg,'target'),(tr,'train')):
    v=[]; 
    for e in range(d['obs'].shape[0]):
        fm=first_move(d,e); z=d['obs'][e][:,51].astype(np.float64); v.append((z[fm-8]-z[fm-2])/6*1000)
    v=np.array(v); print(nm_d,'descent rate before touch mm/step: median %.2f, p10 %.2f, p90 %.2f, max %.2f'%(np.median(v),np.percentile(v,10),np.percentile(v,90),v.max()))
# deepest grip-site depth below the estimated top while the carton stands upright near the floor (both envs)
for d,nm_d in ((tg,'target'),(tr,'train')):
    o=d['obs'].astype(np.float64).reshape(-1,64); top=0.8+TOP_RATIO*(o[:,9]-0.8)
    sf,sd,tl_,_=horiz_geom(o); up=(quat_tilt(o[:,10:14])<8)&(np.abs(o[:,9]-np.median(d['obs'][:,5,9]))<0.004)&(np.abs(sf)<0.03)&(np.abs(sd)<0.03)
    dep=(top-o[:,51])[up]*100
    print(nm_d,'upright carton on floor, hand over it: n',up.sum(),'| depth below top cm: p50 %.2f p90 %.2f p99 %.2f p99.9 %.2f max %.2f'%(np.percentile(dep,50),np.percentile(dep,90),np.percentile(dep,99),np.percentile(dep,99.9),dep.max()))
```