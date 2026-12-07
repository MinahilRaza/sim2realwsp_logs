HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy's phase-driven descent brings the open fingers to bar height before lateral alignment, so the outer finger lands on top of the raised bar. The lower pot bottom relative to the handles also reduces the lift margin.

The surrogate components fit well:
- The eef quaternions are FK rotation times a fixed 45° offset (error < 0.0005). The observed quaternion sign flips between equivalent representations, so I'll pick the sign continuous with the previous step.
- joint_acc ≈ -8.3·v_t + 1.13·a_t, a clean fit for joints 0-5.
- The finger model is rough, but only the open state matters before contact.

Now I'll write the closed-loop free-space replay. Each step it rebuilds the 119-d observation from the modelled arm state and the static pot from the recorded step-0 observation, runs the policy and advances the joint model. I'll validate it on recorded episodes: predicted vs recorded eef positions at steps 5, 10 and 15, for training and target, before any contact. Errors well under 1 cm would make it usable for comparing approach paths under candidate edits.

```python
def quat_from_R(R, prev):
    q=Rot.from_matrix(R).as_quat()
    s=np.sign((q*prev).sum(-1,keepdims=True)); s[s==0]=1
    return q*s
def build_obs(base_obs, st):
    o=base_obs.copy()
    for r in (0,1):
        P=P0 if r==0 else P1; qb=19 if r==0 else 69
        q=st['q'][r]; v=st['v'][r]
        o[:,qb:qb+7]=q; o[:,qb+7:qb+14]=np.cos(q); o[:,qb+14:qb+21]=np.sin(q); o[:,qb+21:qb+28]=v; o[:,qb+28:qb+35]=st['acc'][r]
        pos,R=fk_full(q,P)
        o[:,qb+35:qb+38]=pos
        st['qe'][r]=quat_from_R(R@QOFF[(r,'eef_quat')], st['qe'][r]); st['qs'][r]=quat_from_R(R@QOFF[(r,'quat_site')], st['qs'][r])
        o[:,qb+38:qb+42]=st['qe'][r]; o[:,qb+42:qb+46]=st['qs'][r]
        p=st['gp'][r]; o[:,qb+46]=p; o[:,qb+47]=-p; o[:,qb+48]=st['gv'][r]; o[:,qb+49]=-st['gv'][r]
        h = o[:,7:10] if r==0 else o[:,10:13]
        if r==0: o[:,13:16]=h-pos
        else: o[:,16:19]=h-pos
    return o
JMc={r:np.array([[c[0][0],c[0][1],c[1][0],c[1][1]] for c in (JM0 if r==0 else JM1)]) for r in (0,1)}
def surrogate_rollout(Wd, obs0, T=40):
    """obs0 [N,119] initial observations; returns eef [T+1,2,N,3], actions [T,N,16], obs list"""
    N=len(obs0); st={'q':{},'v':{},'acc':{},'qe':{},'qs':{},'gp':{},'gv':{}}
    for r in (0,1):
        qb=19 if r==0 else 69
        st['q'][r]=obs0[:,qb:qb+7].copy(); st['v'][r]=obs0[:,qb+21:qb+28].copy(); st['acc'][r]=obs0[:,qb+28:qb+35].copy()
        st['qe'][r]=obs0[:,qb+38:qb+42].copy(); st['qs'][r]=obs0[:,qb+42:qb+46].copy(); st['gp'][r]=obs0[:,qb+46].copy(); st['gv'][r]=obs0[:,qb+48].copy()
    obs=obs0.copy(); O=[obs]; Acts=[]
    for t in range(T):
        a=policy_act(Wd,obs); Acts.append(a)
        for r in (0,1):
            ar=a[:,0:7] if r==0 else a[:,8:15]; c=JMc[r]
            q=st['q'][r]; v=st['v'][r]
            st['q'][r]=q+c[:,0]*v+c[:,1]*ar; st['v'][r]=c[:,2]*v+c[:,3]*ar
            st['acc'][r]=ACCM[r][:,0]*v+ACCM[r][:,1]*ar
            cp,cv=GM[r]; g=a[:,7+8*r]; p=st['gp'][r]; gv=st['gv'][r]
            st['gp'][r]=np.clip(cp[0]*p+cp[1]*gv+cp[2]*g+cp[3],0,0.04); st['gv'][r]=cv[0]*p+cv[1]*gv+cv[2]*g+cv[3]
        obs=build_obs(obs,st); O.append(obs)
    return np.array(O), np.array(Acts)
# validate
for nm,OO in [('train',O_tr[[idx[int(s)] for s in seeds_tg]]),('target',O_tg)]:
    Osim,_=surrogate_rollout(W, OO[:,0], T=20)
    for t in (5,10,15,20):
        e0=np.linalg.norm(Osim[t][:,54:57]-OO[:,t,54:57],axis=1); e1=np.linalg.norm(Osim[t][:,104:107]-OO[:,t,104:107],axis=1)
        print(nm,'t',t,'eef err mm r0 median',np.median(e0*1000).round(2),'max',(e0.max()*1000).round(2),' r1 median',np.median(e1*1000).round(2),'max',(e1.max()*1000).round(2))
```