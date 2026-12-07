HYPOTHESIS: The carton is about 3.6 cm shorter. The policy's approach is tuned to the training carton's top: its descent follows proprioception and its close onset follows arm-deceleration and finger-feedback cues, so in about half of target initial states the fingers first close above the shorter carton's top.

The residual F2 failures are episodes whose close onset fires on a dynamics cue that F2 barely moves: their onset is only 1–4 steps later than baseline. Adding a small gripper reluctance closes that gap. F2 at 3.6 cm plus F1 −0.3 gives 83% of target first closes at least 1.5 cm below the top with 2% above the top, matching the training-geometry baseline (83%/1%). F2 at 5 cm plus F1 −0.3 gives 89%/2%. F2 alone needs about 7 cm to reach 87%/4%. Since F2 lowers the whole trajectory, I must check the place phase. If training releases the carton only a few cm above the floor, a large hand shift (7 cm) would push it into the floor, while 3.6 cm would not. I will measure the carton-bottom clearance at release in training and target successes, and the carton-bottom clearance while crossing between bins. Clearances well above the hand shift would make the candidate safe for placing; smaller clearances would limit the shift.

```python
def release_clearance(D, half):
    O=D['obs']; P=D['phases']; rows=[]
    for i in range(O.shape[0]):
        if not D['success'][i]: continue
        g=P[i,:,1]; pl=D['phase_first_step'][i,4]
        if pl<0: continue
        # last grasped step at or before place onset
        gs=np.where(g[:pl+1])[0]
        if len(gs)==0: continue
        tr_=gs[-1]; o=O[i,min(tr_+1,499)]
        # crossing clearance: min bottom while grasped and carton y in [-0.03,0.05]
        oo=O[i,1:]; gg=g[:-1]; m=gg&(oo[:,8]>-0.03)&(oo[:,8]<0.05)
        cross=(oo[m,9]-half-0.80).min() if m.any() else np.nan
        rows.append([o[9]-half-0.80, o[51]-o[9], cross])
    return np.array(rows)
rc_tr=release_clearance(tr,0.081); rc_tg=release_clearance(tg,0.062)
print('TRAIN successes: carton-bottom height above floor at release pct10/50/90',np.percentile(rc_tr[:,0],[10,50,90]).round(3),'| grip-centre offset',np.median(rc_tr[:,1]).round(3),'| min bottom while crossing (above floor) pct0/10/50',np.nanpercentile(rc_tr[:,2],[0,10,50]).round(3))
print('TARGET successes: bottom at release pct10/50/90',np.percentile(rc_tg[:,0],[10,50,90]).round(3),'| offset',np.median(rc_tg[:,1]).round(3),'| crossing pct0/10/50',np.nanpercentile(rc_tg[:,2],[0,10,50]).round(3))
# palm limit evidence: max depth of grip site below top (upright carton, hand within 1.5cm horizontally, fingers open>0.03) in recorded data
for name,D,top in [('train',tr,TOP_TR),('target',tg,TOP_TG)]:
    O=D['obs']; m=(np.linalg.norm(O[:,:,49:51]-O[:,:,7:9],axis=2)<0.015)&(O[:,:,60]>0.03)&(O[:,:,9]<0.9)&(O[:,:,8]<0)
    dep=top-O[:,:,51]; print(name,'max depth with open fingers over carton: pct99/max',np.percentile(dep[m],99).round(3),dep[m].max().round(3))
```