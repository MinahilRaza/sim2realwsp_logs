HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy's phase-driven descent brings the open fingers to bar height before lateral alignment, so the outer finger lands on top of the raised bar. The lower pot bottom also shrinks the lift margin.

The integrator-based gripper model improves as the per-step speed grows (residual velocity 0.0086 at 0.2 vs 0.0123 for slow speeds), so the finger target probably moves quickly. I'll try speeds up to 1 and keep the best. Then I'll rerun the closed-loop validation with two changes: quat_site canonicalised to w ≥ 0, and the gripper integrator state carried in the rollout. The criterion is still a median eef error of a few mm at step 15 for both environments. If the drift stays large, I'll limit surrogate use to short horizons and rely on direct action comparisons instead.

```python
for r in (0,1):
    for sp in [0.3,0.5,1.0]:
        cp,cv,rp,rv=fit_gripper(r,sp)
        if rv<GM[r][3]: GM[r]=(cp,cv,rp,rv,sp)
    print('r',r,'chosen speed',GM[r][4],'res v',GM[r][3].round(5))
def build_obs(base_obs, st):
    o=base_obs.copy()
    for r in (0,1):
        P=P0 if r==0 else P1; qb=19 if r==0 else 69
        q=st['q'][r]; v=st['v'][r]
        o[:,qb:qb+7]=q; o[:,qb+7:qb+14]=np.cos(q); o[:,qb+14:qb+21]=np.sin(q); o[:,qb+21:qb+28]=v; o[:,qb+28:qb+35]=st['acc'][r]
        pos,R=fk_full(q,P); o[:,qb+35:qb+38]=pos
        st['qe'][r]=quat_from_R(R@QOFF[(r,'eef_quat')], st['qe'][r])
        qsite=Rot.from_matrix(R@QOFF[(r,'quat_site')]).as_quat(); qsite=qsite*np.where(qsite[:,3:4]<0,-1,1)
        o[:,qb+38:qb+42]=st['qe'][r]; o[:,qb+42:qb+46]=qsite
        p=st['gp'][r]; o[:,qb+46]=p; o[:,qb+47]=-p; o[:,qb+48]=st['gv'][r]; o[:,qb+49]=-st['gv'][r]
        h = o[:,7:10] if r==0 else o[:,10:13]
        o[:,(13 if r==0 else 16):(16 if r==0 else 19)]=h-pos
    return o
def surrogate_rollout(Wd, obs0, T=40):
    N=len(obs0); st={'q':{},'v':{},'acc':{},'qe':{},'gp':{},'gv':{},'c':{}}
    for r in (0,1):
        qb=19 if r==0 else 69
        st['q'][r]=obs0[:,qb:qb+7].copy(); st['v'][r]=obs0[:,qb+21:qb+28].copy(); st['acc'][r]=obs0[:,qb+28:qb+35].copy()
        st['qe'][r]=obs0[:,qb+38:qb+42].copy(); st['gp'][r]=obs0[:,qb+46].copy(); st['gv'][r]=obs0[:,qb+48].copy(); st['c'][r]=np.zeros(N)
    obs=obs0.copy(); O=[obs]; Acts=[]
    for t in range(T):
        a=policy_act(Wd,obs); Acts.append(a)
        for r in (0,1):
            ar=a[:,0:7] if r==0 else a[:,8:15]; c=JMc[r]; q=st['q'][r]; v=st['v'][r]
            st['q'][r]=q+c[:,0]*v+c[:,1]*ar; st['v'][r]=c[:,2]*v+c[:,3]*ar
            st['acc'][r]=ACCM[r][:,0]*v+ACCM[r][:,1]*ar
            cp,cv,_,_,sp=GM[r]; g=a[:,7+8*r]
            st['c'][r]=np.clip(st['c'][r]-sp*np.sign(g),-1,1)
            p=st['gp'][r]; gv=st['gv'][r]
            st['gp'][r]=np.clip(cp[0]*p+cp[1]*gv+cp[2]*st['c'][r]+cp[3],0,0.04); st['gv'][r]=cv[0]*p+cv[1]*gv+cv[2]*st['c'][r]+cv[3]
        obs=build_obs(obs,st); O.append(obs)
    return np.array(O), np.array(Acts)
for nm,OO in [('train',O_tr[[idx[int(s)] for s in seeds_tg]]),('target',O_tg)]:
    Osim,_=surrogate_rollout(W, OO[:,0], T=20)
    for t in (5,10,15,20):
        e0=np.linalg.norm(Osim[t][:,54:57]-OO[:,t,54:57],axis=1); e1=np.linalg.norm(Osim[t][:,104:107]-OO[:,t,104:107],axis=1)
        print(nm,'t',t,'eef err mm r0 median',np.median(e0*1000).round(2),'max',(e0.max()*1000).round(2),' r1 median',np.median(e1*1000).round(2),'max',(e1.max()*1000).round(2))
```