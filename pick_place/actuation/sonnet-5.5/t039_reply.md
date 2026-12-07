HYPOTHESIS: the arm loop instability is concentrated in a few joints' output rows, so a per-joint output scale can cut the loop gain while keeping most of the net arm drive.

Uniform g=0.5 costs a lot of progress: the slow arm drive on target observations falls to 0.60 of the original (it was 0.82 in mean magnitude, but much of the original magnitude is oscillation that cancels). That is risky, because the original successes already finish at about 150-340 steps and a 1.6x slower arm could push the slow ones past 500. I will therefore check which joint rows actually carry the loop. For states sampled across target episodes, with c=1.4 held fixed, I scale each joint's output row alone to 0.4 and see how much the spectral radius of the delayed loop drops, and which pairs and triples of rows give most of the reduction. If a few rows account for most of it, I can cut those rows hard and leave the others at full drive.

```python
import numpy as np
base_c = remap_inputs(*lead_map(1.4,0.0,None))
def row_scaled(Wd, gvec):
    Wn={k:v.copy() for k,v in Wd.items()}
    for j in range(7): Wn['W2'][j]*=gvec[j]; Wn['b2'][j]*=gvec[j]
    return Wn
# cache Jacobians at sampled target states for base_c (pre-clip), then rescale rows analytically (row scaling is exact for pre-clip Jacobian)
Sx=[(e,t) for e in range(20) for t in range(20,250,19)]
JV=[];JA=[]
for e,t in Sx:
    o=O_tg[e,t]
    JV.append(local_jac(base_c,o,list(range(35,42)),0.01)[:7]); JA.append(local_jac(base_c,o,list(range(42,49)),0.1)[:7])
JV=np.array(JV); JA=np.array(JA)
def radius_stats(gvec):
    rs=np.array([sr(gvec[:,None]*JV[i],gvec[:,None]*JA[i],P_tg)[0] for i in range(len(JV))])
    return rs.mean(), np.percentile(rs,90), (rs>1).mean()
print('states',len(JV),' baseline c=1.4,g=1: mean %.2f p90 %.2f frac>1 %.2f'%radius_stats(np.ones(7)))
print('single-row scaling to 0.4 (others 1):')
for j in range(7):
    g=np.ones(7); g[j]=0.4; print(f'  joint {j}: mean %.3f p90 %.3f frac>1 %.2f'%radius_stats(g))
# leave-one-out: all 0.4 except joint j
print('all rows 0.4 except joint j kept at 1:')
for j in range(7):
    g=np.full(7,0.4); g[j]=1.0; print(f'  keep joint {j}: mean %.3f p90 %.3f frac>1 %.2f'%radius_stats(g))
print('all 0.4: mean %.3f p90 %.3f frac>1 %.2f'%radius_stats(np.full(7,0.4)))
```