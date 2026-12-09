HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz.

The training surrogate is now faithful: 93 successes against 94 recorded, 97% per-rollout agreement, late distance matching to about 2 mm and late speed to 0.031 against 0.034 m/s. The target surrogate is weaker on goals 0 and 1, where independent joints over-ring, and shoulder-arm coupling or a body reaction could explain that. I will try the same kind of coupled linear model for the real joints, driven by the commanded cubic trajectory on a uniform 10 ms grid, and validate it in free run on held-out target rollouts and especially on the quiet late goal-0 data.

```python
DT=0.01
def real_grid(i):
    x=tlogs[i]; tm=x['loop_t']-x['loop_t'][0]; st=x['sent_t']-x['loop_t'][0]
    tg_=np.arange(0,tm[-1],DT)
    new=np.r_[False,np.diff(st)!=0]
    cmds=[(st[k],x['sent'][k]) for k in np.where(new)[0]]
    dd=0.018
    seg=(0.0,x['q'][0].copy(),x['qd'][0].copy(),x['sent'][0].copy()); ptr=0; r=np.zeros((len(tg_),6))
    for s,t in enumerate(tg_):
        while ptr<len(cmds) and cmds[ptr][0]+dd<=t:
            ta=cmds[ptr][0]+dd
            rr,rv_=cubic(seg[1],seg[2],seg[3],0.196,ta-seg[0]); seg=(ta,rr,rv_,cmds[ptr][1]); ptr+=1
        r[s],_=cubic(seg[1],seg[2],seg[3],0.196,t-seg[0])
    q=np.stack([np.interp(tg_,tm,x['q'][:,j]) for j in range(6)],1)
    return tg_,r,q
grids=[real_grid(i) for i in range(20)]
def build_r(sel,na,nb,lead=0):
    X=[];Y=[]
    for i in sel:
        _,r,q=grids[i]; e=q-r; dr=np.diff(r,axis=0,prepend=r[:1]); n=len(r)
        K=np.arange(max(na,nb)+1,n)
        feats=np.concatenate([e[K-m] for m in range(1,na+1)]+[dr[K-m] for m in range(0,nb)]+[np.ones((len(K),1)), np.sin(0*r[K,:1])],1)[:,:-1]
        X.append(feats);Y.append(e[K])
    return np.concatenate(X),np.concatenate(Y)
def free_r(C,i,na,nb):
    _,r,q=grids[i]; e=q-r; dr=np.diff(r,axis=0,prepend=r[:1]); es=e.copy()
    for k in range(max(na,nb)+1,len(r)):
        es[k]=np.concatenate([es[k-m] for m in range(1,na+1)]+[dr[k-m] for m in range(0,nb)]+[[1.0]])@C
    return es+r
def eval_r(C,sel,na,nb):
    num=0;den=0; q_num=0;q_den=0
    for i in sel:
        qs=free_r(C,i,na,nb); _,r,q=grids[i]
        v=np.diff(q,axis=0)/DT; vs=np.diff(qs,axis=0)/DT
        num=num+((v-vs)**2).sum(0); den=den+(v**2).sum(0)
        if i in (0,4,8,12,16): 
            q_num=q_num+(vs[250:]**2).sum(0); q_den=q_den+(v[250:]**2).sum(0)
    return 1-num/den, np.sqrt(q_num/np.maximum(q_den,1e-9))
tr_sel=[0,1,2,3,4,5,6,7,8,9,10,11]; val=[12,13,14,15,16,17,18,19]
for na,nb in [(3,3),(6,6),(10,8)]:
    X,Y=build_r(tr_sel,na,nb)
    lam=1e-7
    C=np.linalg.solve(X.T@X+lam*np.eye(X.shape[1]), X.T@Y)
    r2,amp=eval_r(C,val,na,nb)
    r2b,amp2=eval_r(C,tr_sel,na,nb)
    print(na,nb,'val vel R2',np.round(r2,3),'quiet g0 sim/real amp', np.round(amp,2))
    print('     train vel R2',np.round(r2b,3))
# compare: independent-joint model on the same quiet segments
num=0;den=0; qn=0; qd_=0
for i in val:
    params_idx=list(range(6))
    pos,vel=arm_open(tlogs[i],(PJ[:,0],PJ[:,1],PJ[:,2],PJ[:,3]))
    v=tlogs[i]['qd'][:len(vel)]
    num=num+((v-vel)**2).sum(0); den=den+(v**2).sum(0)
    if i in (12,16): qn=qn+(vel[120:]**2).sum(0); qd_=qd_+(v[120:]**2).sum(0)
print('independent model val R2', np.round(1-num/den,3), 'quiet g0 amp', np.round(np.sqrt(qn/qd_),2))
```