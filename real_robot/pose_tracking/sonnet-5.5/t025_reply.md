HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz, which causes the sustained oscillation.

Open-loop, the surrogate's target path reproduces measured joint velocities with R² mostly 0.9-0.99, so the arm model is right. The closed-loop mismatch therefore comes from something that only matters in feedback. The most obvious candidate is timing, since loop steps that send a command last 29 ms against 20 ms for the others, and the send phase differed from what I assumed. I will rerun the closed loop with each rollout's logged step times, send steps and initial command, and compare ripple amplitude and frequency with the record.

```python
def closed_tg(W, i, T=None, hold=True, dd_add=0.0, use_log=True, phase=0, collect=False):
    x = tlogs[i]
    n = len(x['q']) if T is None else min(T,len(x['q']))
    tm = x['loop_t']-x['loop_t'][0]
    new = np.r_[False, np.diff(x['sent_t'])!=0]
    sendsteps = set(np.where(new)[0])
    dd,tt,ds = REAL; dd+=dd_add
    Wf=W32(W)
    o0 = tg['obs'][i,0].astype(float)
    tgt = o0[OBS_FIELDS['hist5_target_b']][None]; g=o0[OBS_FIELDS['hist5_arm_q_rel']][6]
    ah = o0[150:240].reshape(10,9)[None].copy()
    des=x['filt'][0].copy()
    # state of command path before step 0: logged state after step 0 is recomputed from step 0's own action
    rq=x['ref'][0].copy(); rv=x['refv'][0].copy()
    q=x['q'][0].copy(); v=x['qd'][0].copy()
    seg_t=0.0; seg_q=q.copy(); seg_v=v.copy(); seg_p=x['sent'][0].copy(); seg_D=0.2*ds; queue=[]; t=0.0
    hist=None; held=False; count=0; asum=0; aheld=None
    D=[];S=[];Q=[];A=[];O=[]; V=[]
    for k in range(n):
        q7=np.append(q,g)[None]; v7=np.append(v,0.0)[None]
        tip,tv = fk_batch(q7,v7)
        if k==0:
            hist = np.tile(tg['obs'][i,0,12+23*5:150].astype(float),(6,1)); obs = tg['obs'][i,0:1].astype(np.float32)
        else:
            frame = np.concatenate([q7[0]-DEF7, v7[0], tgt[0], 5*(tgt-tip)[0], tv[0]])
            hist = np.concatenate([hist[1:], frame[None]])
            base = tg['obs'][i,min(k,tg['length'][i]-1),0:12].astype(float) if False else NOM_BASE
            obs = np.concatenate([base, hist.ravel(), ah.ravel()])[None].astype(np.float32)
        a = np.clip(fwd(Wf,obs)[0],-3,3).astype(float)
        D.append(np.linalg.norm(tgt-tip)); S.append(np.linalg.norm(tv)); Q.append(q.copy()); A.append(a); V.append(v.copy())
        if collect: O.append(obs[0])
        ah = np.concatenate([ah[:,1:], a[None,None]],1)
        arm=a[:6].copy()
        if hold:
            dist=D[-1]; vmax=np.abs(rv).max()
            was = held and dist<=0.04
            calm = (not was) and dist<0.02 and vmax<1.0
            count = count+1 if calm else 0
            asum = asum+np.clip(arm,-1,1) if calm else 0
            if was: arm=aheld
            new_h = calm and count>=20
            if new_h: aheld=asum/count; arm=aheld; count=0; asum=0
            held = was or new_h
        if k>0:
            des = 0.5*des+0.5*(CENTER+np.clip(arm,-1,1)*HALF)
            rq,rv = ref_advance(rq,rv,np.clip(des,LOW,UP),0.02)
        if k in sendsteps:
            p,_=ref_advance(rq,rv,np.clip(des,LOW,UP),0.2); queue.append((t+0.007+dd,p))
        tnew = tm[k+1] if k+1<n else t+0.0219
        while t<tnew-1e-9:
            h=min(0.002,tnew-t)
            while queue and queue[0][0]<=t+1e-9:
                _,p=queue.pop(0); r,rvv=cubic(seg_q,seg_v,seg_p,seg_D,t-seg_t); seg_t,seg_q,seg_v,seg_p,seg_D=t,r,rvv,p,0.2*ds
            r,_=cubic(seg_q,seg_v,seg_p,seg_D,t+h-seg_t); al=1-np.exp(-h/max(tt,1e-4)); qn=q+al*(r-q); v=(qn-q)/h; q=qn; t+=h
    out=dict(D=np.array(D),S=np.array(S),Q=np.array(Q),A=np.array(A),V=np.array(V))
    if collect: out['O']=np.stack(O)
    return out
def ripple(Vs, dt=0.0219):
    s = Vs - Vs.mean(0); P = np.abs(np.fft.rfft(s*np.hanning(len(s))[:,None], 1024, axis=0))**2
    f=np.fft.rfftfreq(1024,dt); return f[1+np.argmax(P[1:].sum(1))]
for i in range(4):
    o = closed_tg(W0orig, i, T=365)
    n=len(o['D'])
    recV = tlogs[i]['qd'][n-120:n]
    print(i, 'rec  late d %.3f v %.3f f %.2f qd std'%(dist_speed(tg,i)[0][n-120:n].mean(), dist_speed(tg,i)[1][n-120:n].mean(), ripple(recV)), np.round(recV.std(0),2))
    print(i, 'sim  late d %.3f v %.3f f %.2f qd std'%(o['D'][-120:].mean(), o['S'][-120:].mean(), ripple(o['V'][-120:])), np.round(o['V'][-120:].std(0),2))
    print('     q diff at k=10,30,60,120,300', [np.round(np.abs(o['Q'][k]-tlogs[i]['q'][k]).max(),3) for k in [10,30,60,120,300]])
```