HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz, which causes the sustained oscillation.

Fitting each joint separately, with a small lag and play term, explains the held-out rollouts much better. Velocity R² rises from 0.35 to 0.86 on sh1, 0.69 to 0.92 on el0 and 0.85 to 0.94 on sh0, with the other joints at 0.96-0.99. The shoulder and elbow joints are simply slower than the shared model assumed. I will plug these per-joint dynamics into the closed-loop surrogate and compare amplitude, frequency, distance and success with the 20 recorded target rollouts. A matching limit cycle (and the quiet goal 0) would validate it as an offline test bed.

```python
PJ = np.array(perjoint)  # [6,4] dead,tau,Ds,play
def closed_tg_batch(W, idx, T=400, hold=True, dead_add=0.0, tau_mult=1.0, Ds_mult=1.0, noise=0.0, seed=0, loop_dt=None, phase=None, collect=False, init=None, pj=None, send_every=5, jitter=True, tip_bias=None):
    # vectorised over episodes that share the same step timing
    rng=np.random.default_rng(seed)
    P_ = PJ if pj is None else pj
    dd=P_[:,0]+dead_add; tt=P_[:,1]*tau_mult; ds=P_[:,2]*Ds_mult; play=P_[:,3]
    Wf=W32(W)
    init = init_tg if init is None else init
    q=init['q'][idx].copy(); v=init['qd'][idx].copy(); tgt=init['tgt'][idx]; g=init['g'][idx]
    des=init['des'][idx].copy(); rq=init['rq'][idx].copy(); rv=init['rv'][idx].copy(); ah=init['ah'][idx].copy()
    B=len(idx); h=0.002
    # step durations: send steps last longer (as logged: 29 ms vs 20 ms)
    ph = (4 if phase is None else phase)
    seg_t=np.zeros(6); seg_q=q.copy(); seg_v=v.copy(); seg_p=rq.copy(); seg_D=0.2*ds*np.ones(6); queue=[[] for _ in range(6)]
    lag=q.copy(); m=q.copy(); vel=v.copy(); t=0.0
    seg_t=np.zeros(6); hist=None
    held=np.zeros(B,bool); count=np.zeros(B,int); asum=np.zeros((B,6)); aheld=np.zeros((B,6))
    D=np.zeros((T,B)); S=np.zeros((T,B)); Q=np.zeros((T,B,6)); V=np.zeros((T,B,6)); A=np.zeros((T,B,9)); O=[]; TM=np.zeros(T)
    al=1-np.exp(-h/np.maximum(tt,1e-4))
    for k in range(T):
        TM[k]=t
        q7=np.concatenate([m,g[:,None]],1); v7=np.concatenate([vel,np.zeros((B,1))],1)
        qm=q7; vm=v7
        if noise>0:
            qm=q7+noise*rng.uniform(-0.003,0.003,q7.shape); vm=v7+noise*rng.uniform(-0.03,0.03,v7.shape)
        tipm,tvm=fk_batch(qm,vm); tip,tv=fk_batch(q7,v7)
        frame=np.concatenate([qm-DEF7,vm,tgt,5*(tgt-tipm),tvm],1)
        hist=np.tile(frame[:,None],(1,6,1)) if hist is None else np.concatenate([hist[:,1:],frame[:,None]],1)
        obs=np.concatenate([np.tile(NOM_BASE,(B,1)),hist.reshape(B,-1),ah.reshape(B,-1)],1).astype(np.float32)
        a=np.clip(fwd(Wf,obs),-3,3).astype(float)
        if collect: O.append(obs)
        D[k]=np.linalg.norm(tgt-tip,axis=1); S[k]=np.linalg.norm(tv,axis=1); Q[k]=m; V[k]=vel; A[k]=a
        ah=np.concatenate([ah[:,1:],a[:,None]],1)
        arm=a[:,:6]
        if hold:
            dist=np.linalg.norm(tgt-tipm,axis=1); vmax=np.abs(rv).max(1)
            was=held&(dist<=0.04); calm=(~was)&(dist<0.02)&(vmax<1.0)
            ac=np.clip(arm,-1,1); count=np.where(calm,count+1,0); asum=np.where(calm[:,None],asum+ac,0)
            new=calm&(count>=20); mean=asum/np.maximum(count,1)[:,None]
            arm=np.where(was[:,None],aheld,np.where(new[:,None],mean,arm)); aheld=np.where(new[:,None],mean,aheld); held=was|new
            count=np.where(new,0,count); asum=np.where(new[:,None],0,asum)
        des=0.5*des+0.5*(CENTER+np.clip(arm,-1,1)*HALF)
        goal=np.clip(des,LOW,UP)
        rq,rv=ref_advance(rq,rv,goal,0.02)
        sending=(k%send_every)==ph%send_every
        if sending:
            p,_=ref_advance(rq,rv,goal,0.2)
            for j in range(6): queue[j].append((t+0.0085+dd[j], p[:,j].copy()))
        if loop_dt is not None: dt=loop_dt
        else: dt = 0.0292 if sending else 0.0200
        if jitter and loop_dt is None: dt += rng.uniform(-0.001,0.001)
        tnew=t+dt
        while t<tnew-1e-9:
            hh=min(h,tnew-t)
            for j in range(6):
                while queue[j] and queue[j][0][0]<=t+1e-9:
                    _,p=queue[j].pop(0); r,rvv=cubic(seg_q[:,j],seg_v[:,j],seg_p[:,j],seg_D[j],t-seg_t[j])
                    seg_t[j]=t; seg_q[:,j]=r; seg_v[:,j]=rvv; seg_p[:,j]=p; seg_D[j]=0.2*ds[j]
            r,_=cubic(seg_q,seg_v,seg_p,seg_D[None,:],t+hh-seg_t[None,:])
            lag=lag+(1-np.exp(-hh/np.maximum(tt,1e-4)))*(r-lag)
            mn=np.clip(m,lag-play,lag+play)
            vel=(mn-m)/hh; m=mn; t+=hh
    out=dict(D=D,S=S,Q=Q,V=V,A=A,TM=TM)
    if collect: out['O']=np.stack(O)
    return out
def score_t(o, tmax=8.0):
    TM=o['TM']; w=(TM>tmax-1.0)&(TM<=tmax)
    return ((o['D'][w]<0.05)&(o['S'][w]<0.20)).all(0)
def tg_metrics(o, tmax=8.0):
    TM=o['TM']; w=(TM>tmax-2.5)&(TM<=tmax)
    return o['D'][w].mean(0), o['S'][w].mean(0)
t0=time.time()
otg = closed_tg_batch(W0orig, np.arange(20), T=370, noise=1.0)
print(time.time()-t0, 'success', score_t(otg).sum(), 'T end', otg['TM'][-1])
d,s = tg_metrics(otg)
for gid in range(4):
    idx=[i for i in range(20) if tg['goal_id'][i]==gid]
    rec_d=[]; rec_v=[]; rec_qd=[]
    for i in idx:
        n=min(tg['length'][i],365); dd_,vv_,_=dist_speed(tg,i); k0=max(n-110,100)
        rec_d.append(dd_[k0:n].mean()); rec_v.append(vv_[k0:n].mean()); rec_qd.append(tg['obs'][i,k0:n][:,OBS_FIELDS['hist5_arm_qd']][:,:6].std(0))
    w=(otg['TM']>5.5)&(otg['TM']<=8.0)
    print('goal',gid,'rec d %.3f v %.3f'%(np.mean(rec_d),np.mean(rec_v)),'qd std',np.round(np.mean(rec_qd,0),2))
    print('        sim d %.3f v %.3f'%(d[idx].mean(),s[idx].mean()),'qd std',np.round(otg['V'][w][:,idx].std(0).mean(0),2), 'freq', ripple(otg['V'][w][:,idx[1]]))
```