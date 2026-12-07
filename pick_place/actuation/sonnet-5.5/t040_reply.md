HYPOTHESIS: the earlier loop radius overstated the instability, because it used the pre-clip Jacobian, which treats saturated outputs as if they were still responsive. Only rows that are unsaturated at the time can sustain an oscillation. A saturation-aware radius (zero the rows where the output is clipped) will show how much output reduction is really needed.

The leave-one-out test shows the loop is spread evenly across all seven rows (each row removes only 0.02-0.05 from the radius), so selecting rows by their contribution does not work. But 60% of the arm outputs sit at the clip, where small oscillations have zero gain. A row can only oscillate if its pre-clip value is within ±1. Using the clip-aware Jacobian also lets me evaluate output scaling honestly: scaling the pre-clip down by g unclips some rows, which adds gain back. I will recompute the radius for uniform g and for a variant that cuts the rows with large saturated DC drive harder, with c=1.4 throughout, and report the net drive.

```python
import numpy as np
pre_cache=[policy_forward(base_c,O_tg[e,t][None])[5][0] for e,t in Sx]
pre_cache=np.array(pre_cache)    # [N,8] pre-clip outputs of base_c (c=1.4, g=1)
def radius_stats_clip(gvec):
    rs=[]
    for i in range(len(JV)):
        pre=gvec*pre_cache[i,:7]
        mask=(np.abs(pre)<1.0).astype(float)         # clip active -> zero small-signal gain
        rs.append(sr((gvec*mask)[:,None]*JV[i],(gvec*mask)[:,None]*JA[i],P_tg)[0])
    rs=np.array(rs); return rs.mean(), np.percentile(rs,90), (rs>1).mean()
print('clip-aware loop radius (c=1.4):  mean p90 frac>1 | fraction of rows unsaturated')
for name,g in [('g=1.0',np.ones(7)),('g=0.8',np.full(7,.8)),('g=0.7',np.full(7,.7)),('g=0.6',np.full(7,.6)),('g=0.5',np.full(7,.5)),('g=0.4',np.full(7,.4)),
               ('rows3,5,6 x0.4 rest 1',np.array([1,1,1,.4,1,.4,.4])),('rows0,1,2,4 x0.5, rest 1',np.array([.5,.5,.5,1,.5,1,1]))]:
    m_,p_,f_=radius_stats_clip(g)
    unsat=(np.abs(g*pre_cache[:,:7])<1).mean()
    print(f' {name:26s} {m_:.3f} {p_:.3f} {f_:.2f} | unsat {unsat:.2f}')
# same for the original network (c=1,g=1) for reference
JV0=[];JA0=[];pre0=[]
for e,t in Sx:
    o=O_tg[e,t]; JV0.append(local_jac(W,o,list(range(35,42)),0.01)[:7]); JA0.append(local_jac(W,o,list(range(42,49)),0.1)[:7]); pre0.append(policy_forward(W,o[None])[5][0,:7])
rs=[]
for i in range(len(Sx)):
    mask=(np.abs(pre0[i])<1.0).astype(float); rs.append(sr(mask[:,None]*JV0[i],mask[:,None]*JA0[i],P_tg)[0])
rs=np.array(rs); print(' ORIGINAL network (c=1,g=1): %.3f p90 %.3f frac>1 %.2f'%(rs.mean(),np.percentile(rs,90),(rs>1).mean()))
```