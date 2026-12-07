HYPOTHESIS: the target handle is physically bigger (thicker lever/larger collision geometry) with the same site positions, so the hand is held ~0.5–1 cm further from the handle site and the fingers are blocked at a wider opening (≈0.033–0.040 instead of ≈0.022), which changes the hook geometry and lets the lever slip.

The fingers stall at 0.033–0.040 in the target when the policy commands "close" for 30+ steps, but at ~0.022 in training (where they squeeze the lever); free finger motion is identical, so in the target the fingers are blocked by a wider object — a thicker lever or its bracket. A bigger handle would also hold the hand further from the handle site in every contact phase. I'll test this by comparing, per episode, the minimum hand–handle distance and the mean distance during the turn and pull phases in both environments; a consistent target offset of several mm across episodes (not just the failures) would support the bigger-handle hypothesis, while equal distances would refute it.

```python
def dist_stats(O):
    rows=[]
    for e in range(O.shape[0]):
        d=np.linalg.norm(O[e,:,10:13],axis=1); hq=O[e,:,13]; hz=O[e,:,6]
        mt=(np.abs(hq)>0.3)&(np.abs(hq)<1.3); mp=(hz>0.05)&(hz<0.3)
        rows.append((e,d.min(),d[mt].mean() if mt.sum()>3 else np.nan,d[mp].mean() if mp.sum()>3 else np.nan,np.percentile(d[30:],5)))
    return pd.DataFrame(rows,columns=['ep','dmin','d_turn','d_pull','d_p5'])
X1=dist_stats(tr['obs']); X2=dist_stats(tg['obs'])
print("TRAIN\n",X1.describe().loc[['mean','std','min','max']].round(4))
print("TARGET\n",X2.describe().loc[['mean','std','min','max']].round(4))
# finger stall opening: where a7>0.3 for >=15 consecutive steps and hand near handle (d<0.05), final g
def stall_g(O,A):
    out=[]
    for e in range(O.shape[0]):
        a=A[e,:,7]; g=O[e,:,60]; d=np.linalg.norm(O[e,:,10:13],axis=1)
        run=0
        for t in range(500):
            run=run+1 if a[t]>0.3 else 0
            if run>=15 and d[t]<0.05: out.append(g[t])
    return np.array(out)
s1=stall_g(tr['obs'],tr['actions']); s2=stall_g(tg['obs'],tg['actions'])
print("finger opening during sustained close near handle: train hist",np.histogram(s1,bins=[0,0.01,0.02,0.025,0.03,0.035,0.038,0.041])[0], " target",np.histogram(s2,bins=[0,0.01,0.02,0.025,0.03,0.035,0.038,0.041])[0])
```