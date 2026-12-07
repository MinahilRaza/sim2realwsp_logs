HYPOTHESIS: the hand settles lower in the target because the policy reads the wider closed-finger width and responds with a lower lift height and a sideways drift, so the cube ends up near the 0.84 m threshold.

The first-layer test shows a problem for the simplest fix. Dividing the finger reading by 1.17 about zero distorts the approach-phase actions strongly (mean |Δa| up to 0.14, many above 0.2), because the open width of 0.08 m also gets rescaled. Rescaling about the open state instead leaves the approach unchanged (|Δa| < 0.01) and still changes the hold-phase actions. Before choosing a map, I want direct evidence from the recorded rollouts, without any weight edits, that hold height depends on finger width. I'll check that over the natural variation of cube rotation and size in the 100 training episodes and in the 20 target episodes.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
def hold_summary(o, s, a, t0=200):
    rows=[]
    for e in range(len(o)):
        m = s[e,t0:]
        if m.mean()<0.95: continue
        w = (o[e,t0:,56]-o[e,t0:,57]).mean()
        rows.append((e, w, o[e,t0:,47].mean(), o[e,t0:,2].mean(), o[e,t0:,45].mean(), o[e,t0:,46].mean(), o[e,0,0], o[e,0,1], o[e,t0:,9].mean(), o[e,t0:,7].mean()))
    return np.array(rows)
Htr = hold_summary(o_tr,s_tr,a_tr); Htg = hold_summary(o_tg,s_tg,a_tg)
print('n train', len(Htr), 'n target', len(Htg))
for nm,H in [('train',Htr),('target',Htg)]:
    w=H[:,1]; ez=H[:,2]
    print(nm,'hold width: min %.4f median %.4f max %.4f'%(w.min(),np.median(w),w.max()))
    A = np.c_[w, np.ones(len(w))]
    c = np.linalg.lstsq(A, ez, rcond=None)[0]
    print(nm,'eef z hold vs width: slope %.3f (m/m), corr %.3f; eef z mean %.4f'%(c[0], np.corrcoef(w,ez)[0,1], ez.mean()))
    cz=H[:,3]; c2=np.linalg.lstsq(A,cz,rcond=None)[0]; print(nm,'cube z hold vs width slope %.3f corr %.3f'%(c2[0], np.corrcoef(w,cz)[0,1]))
    ex=H[:,4]; ey=H[:,5]
    print(nm,'eef x vs width slope %.3f, eef y vs width slope %.3f'%(np.linalg.lstsq(A,ex,rcond=None)[0][0], np.linalg.lstsq(A,ey,rcond=None)[0][0]))
# width bins in train: eef z
bins=[0.038,0.044,0.050,0.056,0.062,0.075]
for lo,hi in zip(bins[:-1],bins[1:]):
    m=(Htr[:,1]>=lo)&(Htr[:,1]<hi)
    mt=(Htg[:,1]>=lo)&(Htg[:,1]<hi)
    print('width [%.3f,%.3f): train n=%d eefz=%s cz=%s | target n=%d eefz=%s cz=%s'%(lo,hi,m.sum(), Htr[m,2].mean().round(4) if m.any() else None, Htr[m,3].mean().round(4) if m.any() else None, mt.sum(), Htg[mt,2].mean().round(4) if mt.any() else None, Htg[mt,3].mean().round(4) if mt.any() else None))
```