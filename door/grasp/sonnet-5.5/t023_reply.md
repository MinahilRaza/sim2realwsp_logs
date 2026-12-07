HYPOTHESIS: the target gripper is weaker (about 20% smaller force or gain, judging by the regression coefficients), so the pinch yields under the pull load and degrades to a hook (finger 1 at its limit). Separately, the policy has an intrinsic stall mode, with the hand sitting 3–4 cm away in y and the gripper wide open, that causes most of the failures in both environments.

The late finger widths show that the target hand ends up gripping the lever at a place 1.1 cm wider than in training (0.041 against 0.030), with both fingers at their limits even though a7 > 0. So the saturation of a7 is not the problem; the geometry and force balance of the grasp is. The stalled episodes share a signature: fully open fingers, y offset between −0.026 and −0.044, and z offset between +0.012 and +0.036. I want to know whether the stall is determined early (at the first reach) by the hand–handle offsets, which would point to the policy's alignment behavior. I'll compare hand–handle offsets and finger state at first reach (d < 0.06) between successful and failed episodes.

```python
def reach_feats(O,A,eps):
    rows=[]
    for i in eps:
        d=np.linalg.norm(O[i,:,10:13],axis=1)
        t=np.argmax(d<0.06) if (d<0.06).any() else -1
        if t<0: rows.append((i,-1)+(np.nan,)*8); continue
        # also t+20
        rows.append((i,t,*O[i,t,10:13],O[i,t,60],O[i,t,61],*O[i,min(t+20,499),10:13],O[i,min(t+20,499),60]))
    return pd.DataFrame(rows,columns=['ep','t','hx','hy','hz','q1','q2','hx20','hy20','hz20','q1_20'])
R_tr=reach_feats(O_tr,A_tr,range(100)); R_tg=reach_feats(O_tg,A_tg,range(20))
R_tr['succ']=tr['success'].astype(int); R_tg['succ']=tg['success'].astype(int)
R_tr['stall']=(gm_tr<0.3)&(np.abs(O_tr[:,:,hq]).max(1)<1.0); R_tg['stall']=(gm_tg<0.3)&(np.abs(O_tg[:,:,hq]).max(1)<1.0)
print("train stall eps:", R_tr.index[R_tr.stall].tolist(), " target stall eps:", R_tg.index[R_tg.stall].tolist())
print(R_tr.groupby('stall')[['t','hx','hy','hz','q1','q2','hx20','hy20','hz20','q1_20']].agg(['mean','std']).round(3).T.to_string())
print(R_tg.groupby('stall')[['t','hx','hy','hz','q1','q2','hx20','hy20','hz20','q1_20']].mean().round(3).T.to_string())
print(R_tr[R_tr.stall].round(3).to_string())
print(R_tg[R_tg.stall].round(3).to_string())
# separation: how well does hy20 or q1_20 separate stalls in train?
for c in ['hx','hy','hz','q1','q2','hx20','hy20','hz20','q1_20']:
    a=R_tr[~R_tr.stall][c].dropna(); b=R_tr[R_tr.stall][c].dropna()
    print(c, "nonstall mean %.3f sd %.3f | stall mean %.3f -> z=%.1f"%(a.mean(),a.std(),b.mean(),(b.mean()-a.mean())/a.std()))
```