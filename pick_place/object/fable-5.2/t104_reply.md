HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

The interlock is saved and verified: the on-disk weights reproduce the float64 construction exactly. The push on the gripper output is −9.97 when the site is shallow and the fingers narrow, and −0.04 or less in the other three combinations, so it acts only in the intended corner. A copy is in /work/best_3 and the notes are updated.

One consequence of delaying the closure is not yet checked. The approach is a forward-and-down glide, so if the fingers close several steps later than in the recorded runs, the hand may have travelled further forward or sideways and the carton may no longer sit between the pads. In the C3 trace for seed 8 the forward offset drifted to about 2 cm.

So I will compare horizontal offsets of the carton from the grip site (along the approach direction and along the finger axis) at the moment the fingers narrow to 30 mm under the interlock, on the 100 short-carton approaches and the 20 target approaches, against the same offsets at the recorded first touch in successful episodes. If the interlock's offsets stay within the range seen in recorded successes, the delay is harmless; if they are clearly larger, the release depth needs to come up.

```python
def offsets_at_touch(W,d,milk_z,back,ft=30.0,T=110):
    eps=[e for e in range(d['obs'].shape[0]) if first_close_step(d,e) is not None and first_move(d,e)>20]
    t0s=np.array([max(first_close_step(d,e)-1,first_move(d,e)-back,12) for e in eps])
    ro_=kin_rollout2(W,d,eps,t0s,T=T,milk_z=milk_z); ob=ro_['obs']; top=Z_FLOOR+TOP_RATIO*(ob[:,:,9]-Z_FLOOR); dep=(top-ob[:,:,51])*100; f=ob[:,:,60]*1000
    rows=[]
    for i,e in enumerate(eps):
        hit=np.where(f[i]<=ft)[0]
        if not len(hit): continue
        k=int(hit[0]); sf,sd,tl,_=horiz_geom(ob[i,k:k+1]); 
        krel=np.where(dep[i]>=1.0)[0]; k1=int(krel[0]) if len(krel) else k
        sf1,sd1,_,_=horiz_geom(ob[i,k1:k1+1])
        rows.append((e,dep[i,k],sf[0]*100,sd[0]*100,tl[0],sf1[0]*100,sd1[0]*100,t0s[i]+k))
    return pd.DataFrame(rows,columns=['ep','depth','fwd','side','tilt','fwd_at_1cm','side_at_1cm','step'])
def q_(x): x=np.asarray(x,float); return 'med %.2f p10 %.2f p90 %.2f | |.| med %.2f p90 %.2f max %.2f'%(np.median(x),np.percentile(x,10),np.percentile(x,90),np.median(np.abs(x)),np.percentile(np.abs(x),90),np.abs(x).max())
# recorded reference: offsets at the step before the carton first moved
def rec_offsets(d,mask=None):
    rows=[]
    for e in range(d['obs'].shape[0]):
        fm=first_move(d,e); o=d['obs'][e].astype(np.float64); sf,sd,tl,_=horiz_geom(o[fm-1:fm]); rows.append((e,sf[0]*100,sd[0]*100,bool(d['success'][e]),fm))
    return pd.DataFrame(rows,columns=['ep','fwd','side','succ','fm'])
rtr=rec_offsets(tr); rtg=rec_offsets(tg)
print('RECORDED at first touch (cm): train successes  fwd: %s\n                                              side: %s'%(q_(rtr[rtr.succ].fwd),q_(rtr[rtr.succ].side)))
print('                              train failures   fwd: %s\n                                              side: %s'%(q_(rtr[~rtr.succ].fwd),q_(rtr[~rtr.succ].side)))
print('                              target successes fwd: %s\n                                              side: %s'%(q_(rtg[rtg.succ].fwd),q_(rtg[rtg.succ].side)))
print('                              target failures  fwd: %s\n                                              side: %s'%(q_(rtg[~rtg.succ].fwd),q_(rtg[~rtg.succ].side)))
WD2=current_weights(); WD2={n:np.asarray(WD2[n],dtype=np.float64) for n in WD2}
oD=offsets_at_touch(WD2,tr,MZ_T,18); oD20=offsets_at_touch(WD2,tg,None,30)
print('MODEL, saved interlock, when half-gap first <= 30 mm: 100 short-carton approaches (n=%d)  fwd: %s\n                                              side: %s'%(len(oD),q_(oD.fwd),q_(oD.side)))
print('                                                       20 target approaches (n=%d)        fwd: %s\n                                              side: %s'%(len(oD20),q_(oD20.fwd),q_(oD20.side)))
print('   delay of the 30 mm closure vs recorded first touch, target approaches (steps): med %.0f p10 %.0f p90 %.0f'%tuple(np.percentile(oD20.step.values-np.array([first_move(tg,int(e)) for e in oD20.ep]),[50,10,90])))
oO=offsets_at_touch(Worig,tr,None,18,ft=30.0)
print('MODEL, original weights, tall carton, half-gap first <= 30 mm (n=%d)  fwd: %s\n                                              side: %s'%(len(oO),q_(oO.fwd),q_(oO.side)))
print('frac of interlock approaches with |fwd|>1.5 cm: %.2f, |side|>1.5 cm: %.2f  (recorded train successes: %.2f, %.2f)'%((oD.fwd.abs()>1.5).mean(),(oD.side.abs()>1.5).mean(),(rtr[rtr.succ].fwd.abs()>1.5).mean(),(rtr[rtr.succ].side.abs()>1.5).mean()))
```