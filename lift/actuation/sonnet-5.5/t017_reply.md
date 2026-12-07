HYPOTHESIS: failures in the target come mainly from a higher grasp on the cube. The policy closes roughly 0.6–0.8 cm farther away, because delayed, softer arm commands make it stop descending earlier, and then it lifts to the same end-effector height, so the cube ends up below z = 0.84.

Cube height equals end-effector height minus the grasp offset. I'll check this directly with late-episode statistics (last 100 steps) for eef z, cube z and the eef-cube vertical offset, in training (all 100, split by outcome) and in the target, to see whether the lift plateau is the same and the offset is what differs.

```python
def late_stats(O,S,name,idx=None):
    idx = range(O.shape[0]) if idx is None else idx
    rows=[]
    for e in idx:
        sl=slice(400,500)
        ez=O[e,sl,47].mean(); cz=O[e,sl,2].mean(); dz=(O[e,sl,9]).mean()  # gripper_to_cube z = cube - eef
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
# dist at moment finger closes (first t where finger<0.03) in each ep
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