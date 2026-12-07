HYPOTHESIS: The 2-step action delay combined with a stiffer arm (functionally kp 1.5x at unchanged damping ratio) destabilises the policy's own feedback loops on the arm, mostly in joints 0, 2, 4 and 6. I expect the fast joint_vel and joint_acc pathways to carry it, and that part is untested.

**Predictor:** velocity alone explains only 73%, 60% and 44% of the 2-step displacement in the target (free, near, lifted), but 98-99.7% once the two pending actions are added. A velocity-only W0 edit is therefore the wrong form, which explains run 6.

**Plant:** with action scale fixed, kp goes 50.6 to 76.3 (1.51x) at the same damping ratio 1.02. Fixing kp=50 and freeing damping and scale fits the target as well or better (0.0065 against 0.0107 mrad). So the response is identified, but kp is only the simplest reading of it.

**Cube:** the lifted-phase bias on joint 1 is 0.054 against 0.068 mrad/step. An unchanged load over a 1.42x stiffer response would give about 0.048, so there's no sign of a large mass change. Friction is still untested.

Next I test instability causally, with finite-difference policy Jacobians at recorded target states and the identified linear plant. Closed-loop eigenvalues for the four combinations of delay and gain separate the two causes, and removing one input group at a time localises the pathway. The hypothesis is refuted if delay+gain is stable, or if the predicted oscillation period disagrees with the one in the recorded actions.

```python
# plant (pooled over joints, free phase): v+ = phi v + beta a_exec ; q+ = q + c v + e a_exec
def plant(o,a,d):
    L=lab(o); E,Ti=np.where(L[:,4:120]<=1); Ti=Ti+4
    X=np.stack([o[E,Ti,31:38].ravel(), a[E,Ti-d,:7].ravel()],1)
    cv,r1=np.linalg.lstsq(X,o[E,Ti+1,31:38].ravel(),rcond=None)[:2]; cq,r2=np.linalg.lstsq(X,(o[E,Ti+1,10:17]-o[E,Ti,10:17]).ravel(),rcond=None)[:2]
    yv=o[E,Ti+1,31:38].ravel(); yq=(o[E,Ti+1,10:17]-o[E,Ti,10:17]).ravel()
    return cv[0],cv[1],cq[0],cq[1], 1-((yv-X@cv)**2).sum()/(yv**2).sum(), 1-((yq-X@cq)**2).sum()/(yq**2).sum()
P_tr=plant(m,aM,0); P_tg=plant(tgo,A_tg,2)
print('plant train  phi %.3f beta %.4f c %.4f e %.5f R2v %.4f R2q %.4f'%P_tr); print('plant target phi %.3f beta %.4f c %.4f e %.5f R2v %.4f R2q %.4f'%P_tg)
# joint_acc definition
for nm,o in (('train',m),('target',tgo)):
    fd=(o[:,5:100,31:38]-o[:,4:99,31:38])/0.05; ac=o[:,5:100,38:45]
    print(nm,'joint_acc vs (v(t)-v(t-1))/0.05: corr %.4f slope %.3f'%(np.corrcoef(fd.ravel(),ac.ravel())[0,1],(fd*ac).sum()/(fd*fd).sum()))
# kinematic sensitivity d(obs_k)/dq from recorded one-step differences (data model), pooled train+target reach/near phase
kin=[7,8,9]+list(range(45,56))
def kinJ(t0,t1):
    X=np.concatenate([np.diff(o[:,t0:t1,10:17],axis=1).reshape(-1,7) for o in (tro,tgo)]); Y=np.concatenate([np.diff(o[:,t0:t1],axis=1)[...,kin].reshape(-1,len(kin)) for o in (tro,tgo)])
    Yc=Y.copy(); cub=np.concatenate([np.diff(o[:,t0:t1,0:3],axis=1).reshape(-1,3) for o in (tro,tgo)]); Yc[:,:3]-=cub
    J=np.linalg.lstsq(X,Yc,rcond=None)[0].T
    return J, 1-((Yc-X@J.T)**2).sum(0)/((Yc**2).sum(0)+1e-12)
Jk,r2=kinJ(5,80); print('kinematic Jacobian R2 per channel', np.round(r2,2))
def fdjac(o0,eps=1e-3):
    xs=np.repeat(o0[None],120,0); h=eps*std
    for k in range(60): xs[k,k]+=h[k]; xs[60+k,k]-=h[k]
    out=policy_forward(W,xs)[5]; return ((out[:60]-out[60:])/(2*h[:,None])).T   # 8 x 60
def gains(o0, drop=()):
    J=fdjac(o0)[:7].copy(); raw=policy_forward(W,o0[None])[5][0,:7]; J[np.abs(raw)>1]=0
    for g in drop: J[:,O[g]]=0
    q=o0[10:17]; Kq=J[:,10:17]-J[:,17:24]*np.sin(q)+J[:,24:31]*np.cos(q)+J[:,kin]@Jk
    return Kq, J[:,31:38], J[:,38:45]
def closed(o0,P,d,drop=()):
    phi,beta,c,e=P[:4]; Kq,Kv,Ka=gains(o0,drop); I=np.eye(7); Z=np.zeros((7,7))
    # state q,v,vprev,(pending a(t-1),a(t-2)) ; a(t)=Kq q+Kv v+Ka (v-vprev)/0.05
    K=np.hstack([Kq,Kv+Ka/0.05,-Ka/0.05])
    n=21+7*d; M=np.zeros((n,n)); M[:7,:7]=I; M[:7,7:14]=c*I; M[7:14,7:14]=phi*I; M[14:21,7:14]=I
    if d==0: M[:7,:21]+=e*K; M[7:14,:21]+=beta*K
    else:
        M[:7,n-7:]=e*I; M[7:14,n-7:]=beta*I; M[21:28,:21]=K
        for k in range(1,d): M[21+7*k:28+7*k,21+7*(k-1):28+7*(k-1)]=I
    ev=np.linalg.eigvals(M); k=np.argmax(np.abs(ev)*(np.abs(np.angle(ev))>0.1)); return np.abs(ev[k]), 2*np.pi/max(abs(np.angle(ev[k])),1e-6)
S=[tgo[e,t] for e in range(20) for t in (12,24,36,48,60)]; St=[m[e,t] for e in range(20) for t in (12,24,36,48,60)]
print('\nspectral radius of the oscillatory mode (median / 90th pct / frac>1 / median period of the >1 ones, steps)')
def rep(tag,states,P,d,drop=()):
    r=np.array([closed(s,P,d,drop) for s in states]); u=r[:,0]>1
    print('%-46s %.3f %.3f frac>1 %.2f  period %s'%(tag,np.median(r[:,0]),np.quantile(r[:,0],.9),u.mean(), '%.1f'%np.median(r[u,1]) if u.any() else '-'))
for nm,SS in (('train states',St),('target states',S)):
    rep(nm+': train plant, delay 0',SS,P_tr,0); rep(nm+': train plant, delay 2',SS,P_tr,2)
    rep(nm+': target plant, delay 0',SS,P_tg,0); rep(nm+': target plant, delay 2',SS,P_tg,2)
for g in (['joint_vel'],['joint_acc'],['joint_vel','joint_acc'],['joint_pos'],['joint_pos_cos','joint_pos_sin'],['gripper_to_cube_pos','eef_pos'],['eef_quat','eef_quat_site']):
    rep('train states, target plant+delay, drop '+'+'.join(g),St,P_tg,2,g)
# observed oscillation period in the recorded actions: dominant frequency of detrended a (t 10..70)
for nm,a in (('train',aM),('target',A_tg)):
    seg=a[:,10:70,:7]; seg=seg-seg.mean(1,keepdims=True); F=(np.abs(np.fft.rfft(seg*np.hanning(60)[None,:,None],axis=1))**2).mean(0); f=np.fft.rfftfreq(60)
    print(nm,'dominant period (steps) per joint, excluding <3 cycles:', np.round(1/f[3+np.argmax(F[3:],0)],1), 'power above 3 cycles', np.round(F[3:].sum(0),2))
```