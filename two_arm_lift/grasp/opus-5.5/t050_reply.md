HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 48 shows the trade-off of the constant bias, measured with the target gripper model on the 100 training trajectories.
- **Original policy:** 84% of contacts would be late (the arm has risen more than 5 mm by the time the fingers touch the handle), against 0% with the training gripper.
- **Bias +0.4 to +0.5:** late contacts fall to 12% / 4%, and the median contact time relative to the lowest point (-1 step) matches the training reference exactly.
- **Cost:** 13-20% of contacts become early (fingers touch while the arm is still more than 5 mm above its lowest point). This is because a constant bias gives a variable time lead.

Whether 0.4-0.5 is the right choice depends on whether early contact is as harmful as late contact. The recorded physics can tell me: grasp timing varies naturally across episodes. I will classify every recorded grasp, for both robots in both environments, as early, on-time or late relative to that arm's lowest point, and compare episode success across the classes. If early grasps succeed about as often as on-time ones while late grasps fail more, the bias should lean towards anticipation (about 0.5).

```python
def grasp_timing(o, ph, pa, robot):
    # robot 0: ez col 56, gripper obs; robot1: ez col 106
    ezc = 56 if robot==0 else 106; dcol = slice(13,16) if robot==0 else slice(16,19); acol = 7 if robot==0 else 15; gcol = 2 if robot==0 else 3
    dd=np.linalg.norm(o[...,dcol],axis=-1); on=onset(pa[...,acol], dd)
    res=[]
    for e in range(o.shape[0]):
        if on[e]<0: res.append((np.nan,np.nan)); continue
        seg=o[e,on[e]:on[e]+40,ezc]; tm=on[e]+int(np.argmin(seg)); ezm=seg.min()
        g=np.where(ph[e,on[e]:,gcol])[0]
        if not len(g): res.append((np.nan,np.nan)); continue
        tc=on[e]+g[0]; res.append((tc-tm, o[e,tc,ezc]-ezm))
    return np.array(res)
def classify(r, hthr=0.005):
    cls=np.full(len(r),'none ',dtype=object)
    ok=~np.isnan(r[:,0]); cls[ok]='good '
    cls[ok&(r[:,0]<0)&(r[:,1]>hthr)]='early'; cls[ok&(r[:,0]>0)&(r[:,1]>hthr)]='late '
    return cls
for nm,o,ph,pa,succ in [('train',obs_tr,ph_tr,base_tr['pa'],tr['success']),('target',obs_tg,ph_tg,base_tg['pa'],tg['success'])]:
    for rb in [0,1]:
        r=grasp_timing(o,ph,pa,rb); c=classify(r)
        s='  '.join(f'{k.strip()}: n={np.sum(c==k):3d} succ={np.mean(succ[c==k]) if np.any(c==k) else np.nan:.2f}' for k in ['early','good ','late ','none '])
        print(f'{nm:6s} robot{rb}: {s} | dt med {np.nanmedian(r[:,0]):.1f}, h med {np.nanmedian(r[:,1])*1000:.1f} mm')
# pooled over robots/envs, finer bins of height (signed: negative = early)
allr=[];alls=[]
for o,ph,pa,succ in [(obs_tr,ph_tr,base_tr['pa'],tr['success']),(obs_tg,ph_tg,base_tg['pa'],tg['success'])]:
    for rb in [0,1]:
        r=grasp_timing(o,ph,pa,rb); sh=np.where(r[:,0]<0,-1,1)*r[:,1]*1000; allr.append(sh); alls.append(succ)
allr=np.concatenate(allr); alls=np.concatenate(alls)
for lo,hi in [(-100,-10),(-10,-5),(-5,-2),(-2,2),(2,5),(5,10),(10,100)]:
    m=(allr>=lo)&(allr<hi); print(f'signed height {lo:4d}..{hi:4d} mm: n={m.sum():3d} success {alls[m].mean() if m.any() else np.nan:.2f}')
```