HYPOTHESIS: The carton is about 3.6 cm shorter. The policy's approach is tuned to the training carton's top (close cued mainly by arm deceleration and finger feedback, weakly by relative height), so the fingers often commit at about the shorter carton's top and close on air or on the top edge.

The surrogate reproduces the recorded first closing event in target episodes well. For 13 of 20 seeds the step is within ±3 and the depth below the top within about 7 mm. It captures the failure signature: the first close happens at depth ≈ 0 (at the top) in seeds 0, 1, 4, 6, 15, and above the top in 5, 24, 40. Training comparisons are confounded because on contact the fingers stop at carton width, so the crossing metric there is unreliable. For target geometry I will use the first-crossing depth as the outcome metric.

Next I will put all 100 training initial states into target geometry: training observations from step 5, with the carton centre lowered 1.85 cm and the lagged relative field adjusted. I will validate on the 20 overlapping seeds against the target-obs surrogate. Then I will compare candidate fixes in closed loop by the share of episodes whose first close happens at least 1.5 cm below the top: F2 (perceived hand-height remap), F3 (carton perceived 1.9 cm lower, top-aligned), and F1 (negative gripper bias, as perception-only test via an output shift). The candidate that raises that share most without large side effects is the lead.

```python
def surrogate2(Wc, O, Aa, t0, H, top, dz_milk=0.0, tf=None, grip_shift=0.0, width=0.0245):
    E=O.shape[0]; o=O[:,t0].copy()
    if dz_milk:
        o[:,9]+=dz_milk; R0=Rr.from_quat(o[:,52:56]).as_matrix(); o[:,0:3]+=np.einsum('nji,j->ni',R0,np.array([0,0,dz_milk]))
    q=o[:,14:21].copy(); qd=o[:,35:42].copy(); fq=o[:,60].copy(); fv=o[:,62].copy()
    y=np.array([finger_target_hist(Aa[i,:t0,7],FK_K)[t0] for i in range(E)])
    mp=o[:,7:10].copy(); Rm=Rr.from_quat(o[:,10:14]); eq_prev=o[:,52:56].copy(); es_prev=o[:,56:60].copy()
    res=np.full((E,3),np.nan); done=np.zeros(E,bool); zs=[]
    for t in range(t0,t0+H):
        oi=tf(o) if tf is not None else o
        x,p0,h0,p1,h1,out=policy_forward(Wc,oi); out=out.copy(); out[:,7]+=grip_shift; a=np.clip(out,-1,1)
        q1=q+CQ[:,0]*qd+CQ[:,1]*0.05*a[:,:7]; qd1=CV[:,0]*qd+CV[:,1]*0.05*a[:,:7]; qa1=CA[:,0]*qd+CA[:,1]*0.05*a[:,:7]
        y=np.clip(y-FK_K*np.sign(a[:,7]),0,0.04)
        fq1=np.clip(fq+FCP[0]*fv+FCP[1]*(y-fq),0,0.04); fv1=FCV[0]*fv+FCV[1]*(y-fq)
        p,Rf=fk_pos(q1); Re_=Rf@R_REL
        eq=quat_cont(Rr.from_matrix(Re_).as_quat(),eq_prev); es=quat_cont(Rr.from_matrix(Re_@C_SITE).as_quat(),es_prev)
        Rprev=Rr.from_quat(o[:,52:56]); rel=np.einsum('nji,nj->ni',Rprev.as_matrix(),mp-o[:,49:52])
        rq=(Rprev.inv()*Rm).as_quat(); rq=rq*np.where(rq[:,3:4]<0,-1,1)
        hit=(~done)&(fq1<=width); res[hit,0]=t+1; res[hit,1]=top-p[hit,2]; res[hit,2]=np.linalg.norm(p[hit,:2]-mp[hit,:2],axis=1); done|=hit
        q,qd,fq,fv=q1,qd1,fq1,fv1; eq_prev,es_prev=eq,es
        o=o.copy(); o[:,0:3]=rel; o[:,3:7]=rq; o[:,14:21]=q; o[:,21:28]=np.cos(q); o[:,28:35]=np.sin(q)
        o[:,35:42]=qd; o[:,42:49]=qa1; o[:,49:52]=p; o[:,52:56]=eq; o[:,56:60]=es; o[:,60]=fq; o[:,61]=-fq; o[:,62]=fv; o[:,63]=-fv
        if done.all(): break
    return res
def summarize(res,lab):
    d=res[:,1]; ok=d>=0.015
    print(f'{lab:40s} cross rate {np.mean(~np.isnan(d)):.2f} depth median {np.nanmedian(d):+.4f} p10 {np.nanpercentile(d,10):+.4f} p90 {np.nanpercentile(d,90):+.4f} | frac depth>=1.5cm {np.nanmean(np.where(np.isnan(d),0,ok)):.2f} | frac above top {np.mean(d<0):.2f} | median step {np.nanmedian(res[:,0]):.0f}')
    return d
# validation of transplant: train obs of target seeds, dz_milk -0.0185, from t0=5
r_tp=surrogate2(Worig,Om,Am,5,160,TOP_TG,dz_milk=-0.0185)
r_tg=surrogate2(Worig,To,Ta,5,160,TOP_TG)
print('transplant vs target-obs (seed, depth_tp, depth_tg, step_tp, step_tg)\n',np.c_[seeds_tg,r_tp[:,1],r_tg[:,1],r_tp[:,0],r_tg[:,0]].round(3))
base_tg=summarize(surrogate2(Worig,Oo,Oa,5,160,TOP_TG,dz_milk=-0.0185),'BASE target-geometry (100 init states)')
base_tr=summarize(surrogate2(Worig,Oo,Oa,5,160,TOP_TR),'BASE train-geometry')
```