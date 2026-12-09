HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag, and the standing misses from a position-error feedback that is too weak once the body is frozen.

Both error gains stay stable across all stresses, including up to 160 ms of extra delay on the training side, and they matter most when the arm has friction. Under the strongest play, success rises from 81 (low-pass edit alone) to 90 at x1.3 and 94 at x1.5. x1.5 starts to show a little more residual speed under extreme extra delay (0.02 m/s, still 10 times under the limit). Before picking a value I need to know how the x2.0 failure arises, and whether the edits change the motions themselves (overshoot, settling time, how close the arm comes to the body), since contact ends an episode and the surrogate does not detect it.

```python
def chain_points(Q):
    # returns tip, wrist and forearm points in body frame for joint arrays [T,B,6]
    T_,B_=Q.shape[:2]; q7=np.concatenate([Q.reshape(-1,6), np.zeros((T_*B_,1))],1)
    n=len(q7); R=np.tile(np.eye(3),(n,1,1)); p=np.zeros((n,3)); pts=[]
    for i,ax in enumerate(AXES):
        p=p+R@ORIG[i]; pts.append(p.copy())
        c,s=np.cos(q7[:,i]),np.sin(q7[:,i]); M=np.tile(np.eye(3),(n,1,1))
        if ax==0: M[:,1,1]=c;M[:,1,2]=-s;M[:,2,1]=s;M[:,2,2]=c
        elif ax==1: M[:,0,0]=c;M[:,0,2]=s;M[:,2,0]=-s;M[:,2,2]=c
        else: M[:,0,0]=c;M[:,0,1]=-s;M[:,1,0]=s;M[:,1,1]=c
        R=R@M
    tip=p+R@TIP
    elbow, el1p, wrist = pts[2], pts[3], pts[5]
    P=np.stack([tip, wrist, 0.5*(wrist+tip), el1p, elbow, 0.5*(elbow+el1p), 0.5*(el1p+wrist)],1)
    return P.reshape(T_,B_,-1,3)
BOXH=np.array([0.55,0.25,0.095])
def clearance(Q):
    P=chain_points(Q[::2])
    d=np.abs(P)-BOXH
    outside=np.linalg.norm(np.maximum(d,0),axis=-1); inside=np.minimum(d.max(-1),0)
    sd=outside+inside
    # ground: z = -0.52 in body frame
    gz=P[...,2]+0.52
    return sd.min(axis=(0,2)), gz.min(axis=(0,2))
def transient(o, dt=None):
    D,S,TM=o['D'],o['S'],o['TM']; B=D.shape[1]
    ok=(D<0.05)&(S<0.2)
    settle=np.full(B,np.nan)
    for b in range(B):
        w=TM<=8.0
        bad=np.where(~ok[w,b])[0]
        if len(bad)==0: settle[b]=0
        elif bad[-1]+1<w.sum(): settle[b]=TM[bad[-1]+1]
    return settle, o['S'].max(0)
res_t={}
for label,W in [('original',W0orig),('D',Dw),('D+err1.3',E13),('D+err1.5',E15),('D+err2.0',edit_err(2.0,Dw))]:
    o=sim_tg2(W, init=init_tr, idx=np.arange(100)); o3=simulate_tr(W)
    st,vmax=transient(o); st3,vmax3=transient(o3)
    c,g=clearance(o['Q']); c3,g3=clearance(o3['Q'])
    res_t[label]=(o,o3)
    print(f"{label:10s} TGdiv settle med {np.nanmedian(st):.2f}s p90 {np.nanpercentile(st,90):.2f} n={np.isfinite(st).sum()} vmax med {np.median(vmax):.2f} | train settle med {np.nanmedian(st3):.2f}s p90 {np.nanpercentile(st3,90):.2f} n={np.isfinite(st3).sum()} | clearance body: min {c.min():.3f}/{c3.min():.3f} n<0.02: {(c<0.02).sum()}/{(c3<0.02).sum()} ground min {g.min():.2f}/{g3.min():.2f}")
# recorded training clearance for reference, and which rollouts ended in contact
Qrec=np.nan_to_num(tr['arm_q'].transpose(1,0,2)[:400], nan=0.0)
cr=[]
for i in range(100):
    n=min(tr['length'][i],400); c_,g_=clearance(tr['arm_q'][i,:n][:,None,:]); cr.append(c_[0])
cr=np.array(cr)
print('recorded clearance min', cr.min(), 'n<0.02', (cr<0.02).sum(), '| contact rollouts', [(int(i), round(float(cr[i]),3), int(tr['length'][i])) for i in np.where(tr['end_reason']=='contact')[0]])
o,o3=res_t['D+err2.0']
w=slice(350,400)
bad=np.where(o3['D'][w].mean(0)>0.2)[0]
print('err2.0 far-failing (train):', len(bad), 'late v', np.round(o3['S'][w].mean(0)[bad][:8],2), 'late d', np.round(o3['D'][w].mean(0)[bad][:8],2))
```