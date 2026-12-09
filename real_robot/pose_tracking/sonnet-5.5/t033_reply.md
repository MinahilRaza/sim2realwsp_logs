HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz.

A coupled linear model of the training joints reproduces held-out rollouts with velocity R² 0.945-0.999 and the late ripple size almost exactly, so it replaces the second-order fit. I will add a small velocity read-out for the observation, rebuild the training surrogate, and compare success and late distance and speed with the 100 recorded rollouts. It becomes usable as the "no harm" check if success is close to 94 with matching late statistics.

```python
# velocity read-out for training joints
Xv=[];Yv=[]
for i in range(100):
    n=tr['length'][i]; r=tr['reference_q'][i,:n].astype(float); q=tr['arm_q'][i,:n].astype(float); qd=tr['arm_qd'][i,:n].astype(float)
    for k in range(3,n):
        Xv.append(np.concatenate([(q[k]-q[k-1])/0.02,(q[k-1]-q[k-2])/0.02,(r[k]-r[k-1])/0.02,(r[k-1]-r[k-2])/0.02,(r[k]-q[k])])); Yv.append(qd[k])
Xv=np.array(Xv);Yv=np.array(Yv); CV,*_=np.linalg.lstsq(Xv,Yv,rcond=None)
print('vel readout R2', np.round(1-((Xv@CV-Yv)**2).mean(0)/(Yv**2).mean(0),4))
def simulate_tr(W, init=None, idx=None, T=400, noise=1.0, seed=0, hold=True, collect=False, extra_delay=0):
    rng=np.random.default_rng(seed); Wf=W32(W); init=init_tr if init is None else init
    idx=np.arange(len(init['q'])) if idx is None else idx
    q=init['q'][idx].copy(); v=init['qd'][idx].copy(); tgt=init['tgt'][idx]; g=init['g'][idx]
    des=init['des'][idx].copy(); rq=init['rq'][idx].copy(); rv=init['rv'][idx].copy(); ah=init['ah'][idx].copy(); B=len(idx)
    e=[q-rq]*3; dr=[np.zeros_like(q)]*3; qprev=q-0.02*v; rprev=rq-0.02*rv
    dline=[des.copy() for _ in range(3+extra_delay)]
    hist=None; held=np.zeros(B,bool); count=np.zeros(B,int); asum=np.zeros((B,6)); aheld=np.zeros((B,6))
    D=np.zeros((T,B)); S=np.zeros((T,B)); Q=np.zeros((T,B,6)); V=np.zeros((T,B,6)); A=np.zeros((T,B,9)); O=[]
    for k in range(T):
        q7=np.concatenate([q,g[:,None]],1); v7=np.concatenate([v,np.zeros((B,1))],1); qm=q7; vm=v7
        base=np.tile(NOM_BASE,(B,1))
        if noise>0:
            qm=q7+noise*rng.uniform(-0.005,0.005,q7.shape); vm=v7+noise*rng.uniform(-0.05,0.05,v7.shape)
            base[:,:6]+=noise*rng.normal(0,0.05,(B,6)); base[:,6:9]+=noise*rng.normal(0,0.02,(B,3)); base[:,9:]+=noise*rng.uniform(-0.01,0.01,(B,3))
        tipm,tvm=fk_batch(qm,vm); tvm=tvm+ (base[:,0:3] if noise>0 else 0)*0
        tip,tv=fk_batch(q7,v7)
        frame=np.concatenate([qm-DEF7,vm,tgt,5*(tgt-tipm),tvm],1)
        hist=np.tile(frame[:,None],(1,6,1)) if hist is None else np.concatenate([hist[:,1:],frame[:,None]],1)
        obs=np.concatenate([base,hist.reshape(B,-1),ah.reshape(B,-1)],1).astype(np.float32)
        a=np.clip(fwd(Wf,obs),-3,3).astype(float)
        if collect: O.append(obs)
        D[k]=np.linalg.norm(tgt-tip,axis=1); S[k]=np.linalg.norm(tv,axis=1); Q[k]=q; V[k]=v; A[k]=a
        ah=np.concatenate([ah[:,1:],a[:,None]],1)
        arm=a[:,:6]
        if hold:
            dist=D[k]; vmax=np.abs(rv).max(1)
            was=held&(dist<=0.04); calm=(~was)&(dist<0.02)&(vmax<1.0)
            ac=np.clip(arm,-1,1); count=np.where(calm,count+1,0); asum=np.where(calm[:,None],asum+ac,0)
            new=calm&(count>=20); mean=asum/np.maximum(count,1)[:,None]
            arm=np.where(was[:,None],aheld,np.where(new[:,None],mean,arm)); aheld=np.where(new[:,None],mean,aheld); held=was|new
            count=np.where(new,0,count); asum=np.where(new[:,None],0,asum)
        des=0.5*des+0.5*(CENTER+np.clip(arm,-1,1)*HALF)
        dline=[des.copy()]+dline[:-1]; goal=np.clip(dline[2+extra_delay],LOW,UP)
        r_old=rq.copy()
        for s in range(10):
            cap=np.minimum(1.2,np.abs(goal-rq)/0.10); rq,rv=adv_ref(rq,rv,goal,cap,1.2,8.0,0.002)
        dr=[rq-r_old]+dr[:2]
        feats=np.concatenate([e[0],e[1],e[2],dr[0],dr[1],dr[2],np.ones((B,1))],1)
        en=feats@ARX; e=[en]+e[:2]
        qn=rq+en
        fv=np.concatenate([(qn-q)/0.02,(q-qprev)/0.02,(rq-r_old)/0.02,(r_old-rprev)/0.02,rq-qn],1)
        v=fv@CV; qprev=q; q=qn; rprev=r_old
    out=dict(D=D,S=S,Q=Q,V=V,A=A,TM=np.arange(T)*0.02)
    if collect: out['O']=np.stack(O)
    return out
def score_tr(o): w=slice(350,400); return ((o['D'][w]<0.05)&(o['S'][w]<0.20)).all(0)
otr = simulate_tr(W0orig)
w=slice(350,400)
s_ = score_tr(otr)
print('train surrogate success', s_.sum(), 'recorded', tr['success'].sum(), 'agreement', (s_==tr['success']).mean())
print('fail dist', (~(otr['D'][w]<0.05).all(0)).sum(), 'speed', (~(otr['S'][w]<0.20).all(0)).sum())
print('late speed mean', np.round(otr['S'][w].mean(),3), 'rec', np.round(np.nanmean(rv_),3))
print('late joint vel std rec', np.round(rq_std,3), '\n                 sim', np.round(otr['V'][w].std(0).mean(0),3))
rd_m=np.array([late_rec(i)[0].mean() if late_rec(i)[0] is not None else np.nan for i in range(100)])
m=~np.isnan(rd_m); sd_m=otr['D'][w].mean(0)
print('late dist: corr', np.corrcoef(rd_m[m],sd_m[m])[0,1], 'mean abs diff', np.abs(rd_m-sd_m)[m].mean(), 'median', np.median(np.abs(rd_m-sd_m)[m]), np.mean(rd_m[m]), sd_m[m].mean())
print('disagree', [(int(i), bool(tr['success'][i]), np.round(rd_m[i],3), np.round(sd_m[i],3)) for i in np.where(s_!=tr['success'])[0]])
```