HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy's descent drive is phase-coded by arm configuration and velocity (the joint-position and joint-velocity groups explain most of how the shoulder drive changes) and ignores handle height. The open gripper therefore reaches the raised bar/rim about 10 steps early and misaligned, lands on it, and the remaining downward push blocks the lateral slide that would free it.

The field-swap test shows the shoulder (joint 1) drive in stall states is set mostly by joint positions (+1.1 from swapping in approach configurations) and joint velocities (+0.7), not by handle-related inputs. So the network "knows" when to stop descending only through its own configuration, calibrated to the training bar height. To compare fixes quantitatively and on many more initial states than the 20 recorded, I'll build target-geometry initial states for all 100 training seeds by moving the handles out to 0.169 m radius, z to 0.958, and pot z to 0.884, with the same pot pose. I'll verify them against the 20 recorded target step-0 observations. Then I'll run the closed-loop free-space surrogate and record the radial misalignment when the grip site first comes within 2 cm above the bar. For the original policy this should reproduce the recorded pattern: about 1-2 cm inboard in training geometry, 4-9 cm in target geometry.

```python
def to_target_geom(o):
    o=o.copy(); pc=o[...,0:3].copy()
    for hs in (slice(7,10),slice(10,13)):
        rel=o[...,hs][...,0:2]-pc[...,0:2]
        o[...,hs.start:hs.start+2]=pc[...,0:2]+rel*(0.169/0.155)
        o[...,hs.start+2]=o[...,hs.start+2]+0.028
    o[...,2]=o[...,2]+0.014
    o[...,13:16]=o[...,7:10]-o[...,54:57]; o[...,16:19]=o[...,10:13]-o[...,104:107]
    return o
chk=to_target_geom(O_tr[[idx[int(s)] for s in seeds_tg],0])
print('max abs diff constructed vs recorded target step0:', np.abs(chk-O_tg[:,0]).max().round(5))
init_tr=O_tr[:,0].copy(); init_tg=to_target_geom(init_tr)
def crossing_stats(Wd, init, T=45, zthr=-0.02):
    Osim,Asim=surrogate_rollout(Wd, init, T=T)
    res=np.full((len(init),2,3),np.nan)
    for r in (0,1):
        g=g2h(Osim,r)   # [T+1,N,3]
        ax=handle_axis(Osim,r)
        for n in range(len(init)):
            t=np.where(g[:,n,2]>zthr)[0]
            if len(t)==0: res[n,r]=[T+1,np.nan,np.nan]; continue
            t=t[0]; rad=-(g[t,n,0:2]*ax[t,n]).sum()
            tang=np.linalg.norm(g[t,n,0:2]+rad*ax[t,n])
            res[n,r]=[t,rad,tang]
    return res,Osim,Asim
def summarize(res,label):
    rad=res[:,:,1]; t=res[:,:,0]
    ok=(rad>-0.03)
    print(f'{label}: cross step median {np.nanmedian(t):.0f}; radial median r0 {np.nanmedian(rad[:,0])*100:+.1f}cm r1 {np.nanmedian(rad[:,1])*100:+.1f}cm; frac |inboard|<3cm r0 {ok[:,0].mean():.2f} r1 {ok[:,1].mean():.2f} both {ok.all(1).mean():.2f}; no-cross frac {np.isnan(rad).mean():.2f}')
res_tr0,_,_=crossing_stats(Wt,init_tr); summarize(res_tr0,'ORIGINAL, train geometry')
res_tg0,_,_=crossing_stats(Wt,init_tg); summarize(res_tg0,'ORIGINAL, target geometry')
# compare with recorded crossings
rec=AL[AL.env=='target']; print('recorded target radial median', rec.radial.median().round(3), 'recorded train radial median', AL[AL.env=='train'].radial.median().round(3))
```