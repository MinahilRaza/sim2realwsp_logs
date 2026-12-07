HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

The Jacobians at the stall states explain the inward drift: shoulder j1 = −1 gives +23 mm up but also +10 mm inboard, and the added wrist term (j5 → +1) adds another +7 inboard; the elbow j3 is the joint that trades the two (a = −1: −21 mm inboard i.e. toward the bar, −14 mm down). So a float of (j1 −1, j3 partially negative) can lift while keeping the hand moving toward the bar. I will look at the policy's own joint commands at the stall onsets (to know where clipping bites) and evaluate several additive float vectors — current (j1 −4.5, j5 +1.2), j1 only, j1 with j3 −0.5/−1.0/−1.5, and j1 with j3 and j5 — on all 21 stall onsets: net clipped motion (inboard, along, up). The best candidate should give up ≥ +10 mm/step intended on every onset with the inboard component ≤ 0 (toward the bar) on most.

```python
def net_motion(o, r, d):
    ao=policy_act(Worig,o[None])[0].copy(); sl=slice(0,7) if r==0 else slice(8,15)
    ao[sl]=np.clip(ao[sl]+d,-1,1); Hf=handle_frame(o,r)
    return Hf@intended_batch(o[None],ao[None],r)[0]*1000
stall_states=[]
for _,rw in dtg.iterrows():
    if rw.t0==0: continue
    e=int(np.where(tg['seed']==rw.seed)[0][0]); stall_states.append((int(rw.seed),int(rw.arm),O_tg[e,int(rw.t0)]))
print('policy own clipped action at stall onsets (mean, arm0 j0..j6):', np.round(np.mean([policy_act(Worig,o[None])[0][0:7] for s,r,o in stall_states if r==0],0),2))
print('policy own clipped action at stall onsets (mean, arm1 j0..j6):', np.round(np.mean([policy_act(Worig,o[None])[0][8:15] for s,r,o in stall_states if r==1],0),2))
def dvec(**kw):
    d=np.zeros(7)
    for k,v in kw.items(): d[int(k[1])]=v
    return d
options = {'cur0':dvec(j1=-4.5,j5=1.2),'cur1':dvec(j1=-2.5,j5=0.8),'j1only':dvec(j1=-4.5),'j1_j3m05':dvec(j1=-4.5,j3=-0.5),'j1_j3m10':dvec(j1=-4.5,j3=-1.0),'j1_j3m15':dvec(j1=-4.5,j3=-1.5),'j1_j3m05_j5':dvec(j1=-4.5,j3=-0.5,j5=0.6),'j1_j3m3':dvec(j1=-4.5,j3=-3.0)}
for r in (0,1):
    print(f'--- arm{r}: option -> [inboard, along, up] mm/step intended: median (min..max of up), count up>8, count inboard<=0')
    for nm,d in options.items():
        M=np.array([net_motion(o,r,d) for s,rr,o in stall_states if rr==r])
        print(f'  {nm:12s} med {np.round(np.median(M,0),1)}  up min {M[:,2].min():.1f} max {M[:,2].max():.1f}  n(up>8) {(M[:,2]>8).sum()}/{len(M)}  n(in<=0) {(M[:,0]<=0).sum()}/{len(M)}  in max {M[:,0].max():.1f}')
```