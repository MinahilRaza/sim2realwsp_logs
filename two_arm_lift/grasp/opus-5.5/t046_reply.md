HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while its arm schedule keeps its training timing; robot0 therefore starts moving while its fingers are still closing, and the grasp slips or loads off-centre.

The matched timelines in run 44 confirm the mechanism.
- **Seed 65.** In training the fingers are shut on the handle (gap 0.022) at step 51, and the arm rises from step 52. In the target the gap is still 0.049 at step 51 and 0.025 at step 57. The arm rises on the training schedule anyway, d0 grows to 0.039-0.11, and the fingers close on air (gap 0.003). That is a lag of about 6 steps.
- **Seed 73.** The lag is smaller (2-3 steps), but robot0's arm behaves differently while its fingers close slowly. d0 stays at 0.016-0.020 instead of 0.009-0.015, so the grasp is off-centre and only counts from step 60.

The network's arm actions respond to the perceived finger velocity, which in the target is about half the training value: -0.042 vs -0.072 m/s at matched step 34. This supports both fixes. F1 closes earlier; F2 restores the perceived closing rate, so the arm brakes as it would in training.

To test F2 directly, I will bin robot0's (and robot1's) predicted vertical and pull drive by finger gap during the closing window (close onset to grasp0). I compare training, target, and target with the finger-velocity columns scaled by 1.9. F2 is supported if, in the target, the arm drives up at larger gaps than in training and scaling moves the target curve toward the training curve.

```python
def closing_window(o, ph, on, maxlen=30):
    m=np.zeros(o.shape[:2],bool)
    for e in range(o.shape[0]):
        if on[e]<0: continue
        g0=np.where(ph[e,on[e]:,2])[0]; t1=on[e]+(g0[0] if len(g0) else maxlen); t1=min(t1,on[e]+maxlen)
        m[e,on[e]:t1+1]=True
    return m
cw_tr=closing_window(obs_tr,ph_tr,base_tr['onset']); cw_tg=closing_window(obs_tg,ph_tg,base_tg['onset'])
bins=[0.0,0.03,0.04,0.05,0.06,0.07,0.09]
def binned(o, pa, m):
    g=gap(o); d=drive(pa); out=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        sel=m&(g>=lo)&(g<hi); 
        out.append((sel.sum(), d[0][...,2][sel].mean() if sel.any() else np.nan, d[0][...,1][sel].mean() if sel.any() else np.nan, d[1][...,2][sel].mean() if sel.any() else np.nan))
    return out
Wf2={k:v.copy() for k,v in W_orig.items()}; Wf2['W0'][:,67:69]*=1.9
pa_f2_tg=pre_out(Wf2,obs_tg); pa_f2_tr=pre_out(Wf2,obs_tr)
B=[('train orig',binned(obs_tr,base_tr['pa'],cw_tr)),('target orig',binned(obs_tg,base_tg['pa'],cw_tg)),('target F2',binned(obs_tg,pa_f2_tg,cw_tg)),('train F2',binned(obs_tr,pa_f2_tr,cw_tr))]
print('gap bin      | '+' | '.join(f'{n:>22s}' for n,_ in B)); print('             | '+' | '.join(f'{"n   r0z   r0y   r1z":>22s}' for _ in B))
for i,(lo,hi) in enumerate(zip(bins[:-1],bins[1:])):
    print(f'{lo:.2f}-{hi:.2f}    | '+' | '.join(f'{b[i][0]:4d} {b[i][1]:+.2f} {b[i][2]:+.2f} {b[i][3]:+.2f}' for _,b in B))
# same, but split by finger velocity: still-closing (v<-0.03) vs settled
for nm,o,pa,m in [('train orig',obs_tr,base_tr['pa'],cw_tr),('target orig',obs_tg,base_tg['pa'],cw_tg),('target F2',obs_tg,pa_f2_tg,cw_tg)]:
    v=o[...,67]-o[...,68]; d=drive(pa); g=gap(o)
    for lab,sel in [('moving v<-0.03',m&(v<-0.03)&(g<0.05)),('settled |v|<0.01',m&(np.abs(v)<0.01)&(g<0.05))]:
        print(f'{nm:12s} gap<0.05 {lab:17s} n={sel.sum():4d} r0z {d[0][...,2][sel].mean():+.3f} r0y {d[0][...,1][sel].mean():+.3f} r1z {d[1][...,2][sel].mean():+.3f}')
```