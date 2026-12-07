HYPOTHESIS: failures in the target come mainly from a higher grasp on the cube. The delayed, softer arm stops descending earlier relative to when the fingers close, and the policy then lifts to the same end-effector height, so the cube ends below z = 0.84.

The last cell failed on a function-signature slip (an unused `name` argument). I'll fix it and rerun the same late-episode comparison, since I still need to check whether the eef plateau height is the same in both environments and the cube-to-eef offset is what differs.

```python
def late_stats(O,S,idx=None):
    idx = range(O.shape[0]) if idx is None else idx
    rows=[]
    for e in idx:
        sl=slice(400,500)
        ez=O[e,sl,47].mean(); cz=O[e,sl,2].mean(); dz=(O[e,sl,9]).mean()
        dist=np.linalg.norm(O[e,sl,7:10],axis=1).mean(); fing=O[e,sl,56].mean()
        rows.append((e,S[e],ez,cz,dz,dist,fing))
    return np.array(rows)
Ltr=late_stats(O_tr,tr['success']); Ltg=late_stats(O_tg,tg['success'])
for nm,L in (("TRAIN",Ltr),("TARGET",Ltg)):
    for s in (1,0):
        m=L[:,1]==s
        if m.sum(): print(f"{nm} success={s} n={m.sum():3d} eef_z {L[m,2].mean():.3f}±{L[m,2].std():.3f} cube_z {L[m,3].mean():.3f}±{L[m,3].std():.3f} (cube-eef)_z {L[m,4].mean():.3f}±{L[m,4].std():.3f} dist {L[m,5].mean():.3f} finger {L[m,6].mean():.4f}")
print("\nTARGET per-episode (e, succ, eef_z, cube_z, dz, dist, finger):")
print(np.round(Ltg,3))
print("\nTRAIN failures:"); print(np.round(Ltr[Ltr[:,1]==0],3))
def grasp_dist(O):
    out=[]
    for e in range(O.shape[0]):
        f=np.where(O[e,:,56]<0.03)[0]
        if len(f)==0: out.append((np.nan,np.nan)); continue
        t=f[0]; out.append((np.linalg.norm(O[e,t,7:10]), O[e,t,47]))
    return np.array(out)
gtr=grasp_dist(O_tr); gtg=grasp_dist(O_tg)
print("\ndist at first finger<0.03: train mean %.4f sd %.4f ; target mean %.4f sd %.4f"%(np.nanmean(gtr[:,0]),np.nanstd(gtr[:,0]),np.nanmean(gtg[:,0]),np.nanstd(gtg[:,0])))
print("matched eps 0..19 train:",gtr[:20,0].round(3)); print("target:",gtg[:,0].round(3))
```