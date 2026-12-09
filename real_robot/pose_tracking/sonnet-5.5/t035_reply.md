HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz.

The coupled model of the real arm does better on held-out rollouts, with free-run velocity R² 0.95-0.98 on all six joints against 0.89-0.985 for independent joints. I will put it into the target closed loop with the logged loop timing (30 ms on send steps, 20 ms otherwise) and compare success, distance, speed and per-joint ripple per goal with the recorded rollouts. If the coupled version also reproduces the quiet goal 0 and the ripple sizes, I will use it as the main target test bed and keep the independent-joint model as a second opinion.

```python
X,Y=build_r(range(20),6,6); RARX=np.linalg.solve(X.T@X+1e-7*np.eye(X.shape[1]), X.T@Y)
def sim_tg2(W, init=None, idx=None, T=370, noise=1.0, seed=0, hold=True, collect=False, dead=0.018, na=6, nb=6, C=None, phase=4, jitter=True, dur=0.196, send_every=5, dt_scale=1.0, model='arx', gain_e=1.0):
    rng=np.random.default_rng(seed); Wf=W32(W); init=init_tg if init is None else init
    C=RARX if C is None else C
    idx=np.arange(len(init['q'])) if idx is None else idx
    q=init['q'][idx].copy(); v=init['qd'][idx].copy(); tgt=init['tgt'][idx]; g=init['g'][idx]
    des=init['des'][idx].copy(); rq=init['rq'][idx].copy(); rv=init['rv'][idx].copy(); ah=init['ah'][idx].copy(); B=len(idx)
    # arm model state: cubic reference + ARX residual on a 10 ms grid
    seg_t=0.0; seg_q=q.copy(); seg_v=v.copy(); seg_p=rq.copy(); queue=[]
    ehist=[q - q]*na; r_prev=q.copy(); drh=[np.zeros_like(q)]*nb
    gi=0  # grid index
    qg=q.copy(); qgprev=q-0.01*v
    lag=q.copy()
    hist=None; held=np.zeros(B,bool); count=np.zeros(B,int); asum=np.zeros((B,6)); aheld=np.zeros((B,6))
    D=np.zeros((T,B)); S=np.zeros((T,B)); Q=np.zeros((T,B,6)); V=np.zeros((T,B,6)); A=np.zeros((T,B,9)); TM=np.zeros(T); O=[]
    t=0.0
    for k in range(T):
        TM[k]=t
        vel=(qg-qgprev)/0.01
        q7=np.concatenate([qg,g[:,None]],1); v7=np.concatenate([vel,np.zeros((B,1))],1); qm=q7; vm=v7
        base=np.tile(NOM_BASE,(B,1))
        if noise>0:
            qm=q7+noise*rng.uniform(-0.001,0.001,q7.shape); vm=v7+noise*rng.uniform(-0.02,0.02,v7.shape)
        tipm,tvm=fk_batch(qm,vm); tip,tv=fk_batch(q7,v7)
        frame=np.concatenate([qm-DEF7,vm,tgt,5*(tgt-tipm),tvm],1)
        hist=np.tile(frame[:,None],(1,6,1)) if hist is None else np.concatenate([hist[:,1:],frame[:,None]],1)
        obs=np.concatenate([base,hist.reshape(B,-1),ah.reshape(B,-1)],1).astype(np.float32)
        a=np.clip(fwd(Wf,obs),-3,3).astype(float)
        if collect: O.append(obs)
        D[k]=np.linalg.norm(tgt-tip,axis=1); S[k]=np.linalg.norm(tv,axis=1); Q[k]=qg; V[k]=vel; A[k]=a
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
        sending=(k%send_every)==phase%send_every
        if sending:
            p,_=ref_advance(rq,rv,goal,0.2)
            queue.append((t+0.0085+dead, p.copy()))
        nsub = 3 if sending else 2
        if jitter and not sending and rng.random()<0.1: nsub=3
        for s in range(nsub):
            tn = t + 0.01*dt_scale
            while queue and queue[0][0] <= tn:
                ta,p = queue.pop(0)
                rr,rvv=cubic(seg_q,seg_v,seg_p,dur,ta-seg_t); seg_t,seg_q,seg_v,seg_p=ta,rr,rvv,p
            r_new,_ = cubic(seg_q,seg_v,seg_p,dur,tn-seg_t)
            drh=[r_new-r_prev]+drh[:nb-1]
            feats=np.concatenate(ehist[:na]+drh+[np.ones((B,1))],1)
            en=feats@C
            ehist=[en]+ehist[:na-1]
            qgprev=qg; qg=np.clip(r_new+gain_e*en, LOW-0.02, UP+0.02); r_prev=r_new
            t=tn
    out=dict(D=D,S=S,Q=Q,V=V,A=A,TM=TM)
    if collect: out['O']=np.stack(O)
    return out
def compare_rec(o):
    d,s=tg_metrics(o); w=(o['TM']>5.5)&(o['TM']<=8.0)
    for gid in range(4):
        idx=[i for i in range(20) if tg['goal_id'][i]==gid]
        rec_d=[]; rec_v=[]; rec_qd=[]
        for i in idx:
            n=min(tg['length'][i],365); dd_,vv_,_=dist_speed(tg,i); k0=max(n-110,100)
            rec_d.append(dd_[k0:n].mean()); rec_v.append(vv_[k0:n].mean()); rec_qd.append(tg['obs'][i,k0:n][:,OBS_FIELDS['hist5_arm_qd']][:,:6].std(0))
        print('goal',gid,'rec d %.3f v %.3f'%(np.mean(rec_d),np.mean(rec_v)),'qd std',np.round(np.mean(rec_qd,0),2),'f', 4.19)
        print('        sim d %.3f v %.3f'%(d[idx].mean(),s[idx].mean()),'qd std',np.round(o['V'][w][:,idx].std(0).mean(0),2), 'f', np.round(ripple(o['V'][w][:,idx[1]]),2))
o2 = sim_tg2(W0orig)
print('success', score_t(o2).sum(), '/20  T', o2['TM'][-1])
compare_rec(o2)
```