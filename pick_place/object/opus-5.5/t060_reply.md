HYPOTHESIS: The carton is about 3.6 cm shorter. The policy's approach is tuned to the training carton's top (close cued mainly by arm deceleration and finger feedback, weakly by relative height), so the fingers often commit 3.6 cm too high and close on air or on the top edge.

Both derived fields are now explained exactly. eef_quat_site is eef_quat rotated by a fixed 90° about z, and milk_to_eef_quat is the quaternion of R_eef⁻¹R_milk (median error 0.0005), with the sign convention w ≥ 0. eef_quat uses MuJoCo's continuous sign, which I will match to the recorded value at the start. I will now implement the vectorised closed-loop surrogate and validate it with the original weights on all 20 target and 100 training episodes, starting at step 30. The outcome metric is the grip-site depth below the carton top when the fingers first close to 24.5 mm (carton width), computed the same way in recorded and simulated data. It is a usable offline test if simulated depths correlate with recorded ones and reproduce the shift between environments: training about +2 to +3 cm below the top, target failures near or above the top.

```python
CQ=np.array([dyn[j][0] for j in range(7)]); CV=np.array([dyn[j][1] for j in range(7)]); CA=np.array([dyn[j][2] for j in range(7)])
R_REL=Rrel.mean(0)  # flange->eef
def quat_cont(qnew, qref):
    s=np.sign((qnew*qref).sum(-1,keepdims=True)); s[s==0]=1; return qnew*s
def surrogate(Wc, O, Aa, t0=30, H=140, top=None, dz_milk=0.0, width=0.0245):
    E=O.shape[0]
    o=O[:,t0].copy(); o[:,9]+=dz_milk
    q=o[:,14:21].copy(); qd=o[:,35:42].copy(); qa=o[:,42:49].copy()
    fq=o[:,60].copy(); fv=o[:,62].copy()
    y=np.array([finger_target_hist(Aa[i,:t0,7],FK_K)[t0] for i in range(E)])
    mp=o[:,7:10].copy(); mq=o[:,10:14].copy(); Rm=Rr.from_quat(mq)
    eq_prev=o[:,52:56].copy(); es_prev=o[:,56:60].copy()
    res=np.full((E,3),np.nan); done=np.zeros(E,bool)  # step, depth, eef_z at crossing
    traj=[]
    for t in range(t0,t0+H):
        a=policy_act(Wc,o); traj.append((o[:,51].copy(),fq.copy(),a[:,7].copy()))
        # dynamics
        q1=q+CQ[:,0]*qd+CQ[:,1]*0.05*a[:,:7]; qd1=CV[:,0]*qd+CV[:,1]*0.05*a[:,:7]; qa1=CA[:,0]*qd+CA[:,1]*0.05*a[:,:7]
        y=np.clip(y-FK_K*np.sign(a[:,7]),0,0.04)
        fq1=np.clip(fq+FCP[0]*fv+FCP[1]*(y-fq),0,0.04); fv1=FCV[0]*fv+FCV[1]*(y-fq)
        p,Rf=fk_pos(q1); Re_=Rf@R_REL
        eq=quat_cont(Rr.from_matrix(Re_).as_quat(),eq_prev); es=quat_cont(Rr.from_matrix(Re_@C_SITE).as_quat(),es_prev)
        # lagged relative fields use previous step's eef (fields of o)
        Rprev=Rr.from_quat(o[:,52:56])
        rel=np.einsum('nji,nj->ni',Rprev.as_matrix(),mp-o[:,49:52])
        rq=(Rprev.inv()*Rm).as_quat(); rq=rq*np.where(rq[:,3:4]<0,-1,1)
        hit=(~done)&(fq1<=width)
        res[hit,0]=t+1; res[hit,1]=top-p[hit,2]; res[hit,2]=p[hit,2]; done|=hit
        q,qd,qa,fq,fv=q1,qd1,qa1,fq1,fv1; eq_prev,es_prev=eq,es
        o=o.copy(); o[:,0:3]=rel; o[:,3:7]=rq; o[:,14:21]=q; o[:,21:28]=np.cos(q); o[:,28:35]=np.sin(q)
        o[:,35:42]=qd; o[:,42:49]=qa; o[:,49:52]=p; o[:,52:56]=eq; o[:,56:60]=es
        o[:,60]=fq; o[:,61]=-fq; o[:,62]=fv; o[:,63]=-fv
        if done.all(): break
    return res,traj
def recorded_cross(O,t0=30,top=None,width=0.0245):
    r=np.full((O.shape[0],2),np.nan)
    for i in range(O.shape[0]):
        idx=np.where(O[i,t0:,60]<=width)[0]
        if len(idx): t=idx[0]+t0; r[i]=[t,top-O[i,t,51]]
    return r
TOP_TG=0.8624+0.062; TOP_TR=0.8809+0.081
W0w=load_original  # placeholder
Worig={n:load_original(n) for n in NAMES}
sim_tg,_=surrogate(Worig,To,Ta,top=TOP_TG); rec_tg=recorded_cross(To,top=TOP_TG)
sim_tr,_=surrogate(Worig,Oo,Oa,top=TOP_TR); rec_tr=recorded_cross(Oo,top=TOP_TR)
print('TARGET seed | rec step depth | sim step depth')
print(np.c_[seeds_tg,tg['success'],rec_tg,sim_tg[:,:2]].round(3))
m=~np.isnan(rec_tr[:,1])&~np.isnan(sim_tr[:,1])
print('TRAIN: rec depth median',np.nanmedian(rec_tr[:,1]).round(4),'sim depth median',np.nanmedian(sim_tr[:,1]).round(4),
      'corr depth',np.corrcoef(rec_tr[m,1],sim_tr[m,1])[0,1].round(3),'corr step',np.corrcoef(rec_tr[m,0],sim_tr[m,0])[0,1].round(3),
      '| frac depth<0.01 rec/sim',(rec_tr[:,1]<0.01).mean(),(sim_tr[:,1]<0.01).mean())
```