HYPOTHESIS: The carton is about 3.6 cm shorter. The policy's approach is tuned to the training carton's top (descent and close timing from proprioception and dynamics), so in about half of target initial states the fingers first close above the shorter carton's top.

The full-episode surrogate is badly miscalibrated: it predicts 4% success in training geometry against 86% recorded. So its contact or grasp logic is wrong. I will not use it for decisions until it is fixed, and I will rely on the first-close surrogate, which was validated on target episodes. To see why, I will log the first finger crossing in training geometry: its depth below the top, horizontal offset between grip site and carton axis, and the step. I will compare these against recorded training grasp states (depth 1.5–4.6 cm, horizontal offset under about 1.2 cm). I expect the culprit to be either my 2 cm horizontal criterion (the surrogate's horizontal error may be larger) or depths beyond 5 cm, because the surrogate has no palm or contact stop. The fix to the surrogate follows from whichever it is.

```python
def first_cross_debug(Wc,O,Aa,top_off,t0=5,dz_milk=0.0,fc=0.0225,H=200):
    E=O.shape[0]; o=O[:,t0].copy()
    if dz_milk:
        o[:,9]+=dz_milk; R0=Rr.from_quat(o[:,52:56]).as_matrix(); o[:,0:3]+=np.einsum('nji,j->ni',R0,np.array([0,0,dz_milk]))
    q=o[:,14:21].copy(); qd=o[:,35:42].copy(); fq=o[:,60].copy(); fv=o[:,62].copy()
    y=np.array([finger_target_hist(Aa[i,:t0,7],FK_K)[t0] for i in range(E)]); mp=o[:,7:10].copy()
    eq_prev=o[:,52:56].copy(); es_prev=o[:,56:60].copy(); res=np.full((E,4),np.nan); done=np.zeros(E,bool)
    for t in range(t0,t0+H):
        a=policy_act(Wc,o)
        q1=q+CQ[:,0]*qd+CQ[:,1]*0.05*a[:,:7]; qd1=CV[:,0]*qd+CV[:,1]*0.05*a[:,:7]; qa1=CA[:,0]*qd+CA[:,1]*0.05*a[:,:7]
        y=np.clip(y-FK_K*np.sign(a[:,7]),0,0.04); fq1=np.clip(fq+FCP[0]*fv+FCP[1]*(y-fq),0,0.04); fv1=FCV[0]*fv+FCV[1]*(y-fq)
        p,Rf=fk_pos(q1); Re_=Rf@R_REL
        cross=(~done)&(fq1<=fc)
        res[cross]=np.c_[np.full(cross.sum(),t+1),(mp[cross,2]+top_off)-p[cross,2],np.linalg.norm(p[cross,:2]-mp[cross,:2],axis=1),p[cross,2]]; done|=cross
        Rprev=Rr.from_quat(o[:,52:56]); relp=np.einsum('nji,nj->ni',Rprev.as_matrix(),mp-o[:,49:52])
        rq=(Rprev.inv()*Rr.from_quat(o[:,10:14])).as_quat(); rq=rq*np.where(rq[:,3:4]<0,-1,1)
        q,qd,fq,fv=q1,qd1,fq1,fv1
        eq=quat_cont(Rr.from_matrix(Re_).as_quat(),eq_prev); es=quat_cont(Rr.from_matrix(Re_@C_SITE).as_quat(),es_prev); eq_prev,es_prev=eq,es
        o=o.copy(); o[:,0:3]=relp; o[:,3:7]=rq; o[:,14:21]=q; o[:,21:28]=np.cos(q); o[:,28:35]=np.sin(q)
        o[:,35:42]=qd; o[:,42:49]=qa1; o[:,49:52]=p; o[:,52:56]=eq; o[:,56:60]=es; o[:,60]=fq; o[:,61]=-fq; o[:,62]=fv; o[:,63]=-fv
        if done.all(): break
    return res
dbg=first_cross_debug(Worig,Oo,Oa,0.081)
print('sim first cross (train geom): depth pct10/50/90',np.nanpercentile(dbg[:,1],[10,50,90]).round(4),' hd pct10/50/90',np.nanpercentile(dbg[:,2],[10,50,90]).round(4))
# recorded at grasp onset in training
hd_rec=[];dp_rec=[]
for i in range(100):
    g=tr['phase_first_step'][i,1]
    if g>0: o=Oo[i,min(g+1,499)]; hd_rec.append(np.linalg.norm(o[49:51]-o[7:9])); dp_rec.append(o[9]+0.081-o[51])
print('recorded grasp onset (train): depth pct10/50/90',np.percentile(dp_rec,[10,50,90]).round(4),' hd pct10/50/90',np.percentile(hd_rec,[10,50,90]).round(4))
print('sim hd at first cross for 15 eps:',dbg[:15,2].round(3))
print('rec hd for same eps:', np.array([np.linalg.norm(Oo[i,min(tr['phase_first_step'][i,1]+1,499),49:51]-Oo[i,min(tr['phase_first_step'][i,1]+1,499),7:9]) if tr['phase_first_step'][i,1]>0 else np.nan for i in range(15)]).round(3))
```