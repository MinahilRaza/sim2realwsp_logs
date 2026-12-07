HYPOTHESIS: A constant 3-step action delay plus a 1.5 times stiffer arm controller (kp about 75) makes the policy's feedback loop unstable, so the arm limit-cycles, grasps off-centre and drops the cube.

The kinematic model is accurate: the remembered Panda parameters reproduce the recorded eef_pos to 0.05 mm, the geometric Jacobian predicts eef displacement to about 10% of its size, and both quaternion rates follow the xyzw world-frame rule. I can now compute how every observation entry changes with joint motion, and so the policy's gain matrices da/dq, da/dv and da/dacc on recorded states (central finite differences of forward passes, used only for diagnosis). With those I compute the spectral radius of the linearised loop for training (delay 0, A=.454, B=.0878), delay only, stiffness only, and the full target. The hypothesis predicts a radius below 1 in training, above 1 in the target, and shows how much each factor contributes.

```python
def obs_tangent(o,grasped):
    """d obs / d q (60x7), excluding vel and acc"""
    q=o[10:17].astype(float); Jp,Jw=jac(q); M=np.zeros((60,7))
    M[10:17]=np.eye(7); M[17:24]=np.diag(-np.sin(q)); M[24:31]=np.diag(np.cos(q)); M[45:48]=Jp
    for sl in (slice(48,52),slice(52,56)):
        qq=o[sl].astype(float)
        for j in range(7): M[sl,j]=quat_rate(Jw[:,j],qq)
    if grasped:
        M[0:3]=Jp
        for j in range(7): M[3:7,j]=quat_rate(Jw[:,j],o[3:7].astype(float))
    else: M[7:10]=-Jp
    return M
def raw_out(Wt,ob): return policy_forward(Wt,ob)[5]
W=current_weights()
print('is fwd out clipped?', np.abs(raw_out(W,tr['obs'][0])).max())
def pre_out(Wt,ob):
    f=policy_forward(Wt,ob); return f[4]@Wt['W2'].T+Wt['b2']
def jac_dirs(Wt,o,D,eps):
    """directional derivatives of unclipped action along columns of D (60xk)"""
    o=o.astype(float); pts=np.concatenate([o+eps*D.T,o-eps*D.T]); y=pre_out(Wt,pts); k=D.shape[1]
    return ((y[:k]-y[k:])/(2*eps)).T  # 8xk
Ivel=np.zeros((60,7)); Ivel[31:38]=np.eye(7); Iacc=np.zeros((60,7)); Iacc[38:45]=np.eye(7)
def gains(Wt,o,grasped,clipmask=True):
    M=obs_tangent(o,grasped); K=jac_dirs(Wt,o,M,1e-3)[:7]; Kv=jac_dirs(Wt,o,Ivel,1e-2)[:7]; Ka=jac_dirs(Wt,o,Iacc,1e-1)[:7]
    if clipmask:
        y=pre_out(Wt,o[None].astype(float))[0][:7]; m=(np.abs(y)<1).astype(float)[:,None]; K,Kv,Ka=K*m,Kv*m,Ka*m
    return K,Kv,Ka
def plant(kp,scale=0.05,dt=.05):
    w=np.sqrt(kp); e=np.exp(-w*dt)
    # q' = q + g1*v + h1*a ; v' = g2*v + h2*a
    return dt*e, scale*(1-(1+w*dt)*e), (1-w*dt)*e, scale*w*w*dt*e
def closed(K,Kv,Ka,kp,d,scale=0.05,dt=.05):
    g1,h1,g2,h2=plant(kp,scale)
    n=7; N=n*(3+d)  # q, v, v_prev, a_{t-1}..a_{t-d}
    S=np.zeros((N,N)); I=np.eye(n)
    # a_t = K q + Kv v + Ka (v - vprev)/dt
    At=np.zeros((n,N)); At[:,0:n]=K; At[:,n:2*n]=Kv+Ka/dt; At[:,2*n:3*n]=-Ka/dt
    if d==0: app=At
    else:
        app=np.zeros((n,N)); app[:,n*(2+d):n*(3+d)]=I
    S[0:n]=h1*app; S[0:n,0:n]+=I; S[0:n,n:2*n]+=g1*I
    S[n:2*n]=h2*app; S[n:2*n,n:2*n]+=g2*I
    S[2*n:3*n,n:2*n]=I
    for k in range(d):
        if k==0: S[3*n:4*n]=At
        else: S[n*(3+k):n*(4+k),n*(2+k):n*(3+k)]=I
    return S
def rho(S): return np.abs(np.linalg.eigvals(S)).max()
def table(Wt,states,kps,label):
    G=[gains(Wt,o,g,clip) for o,g,clip in states]
    print(label, ' '.join(f'kp{kp}d{d}: med {np.median([rho(closed(*x,kp,d)) for x in G]):.3f} p90 {np.percentile([rho(closed(*x,kp,d)) for x in G],90):.3f} |' for kp,d in kps))
    return G
def states(d,phase,n,seed=0):
    r=np.random.default_rng(seed); out=[]
    while len(out)<n:
        i=r.integers(len(d['obs'])); 
        if phase=='approach': t=r.integers(20,70); ok=not d['is_success'][i,t]; g=False
        elif phase=='near': 
            t=r.integers(60,100); gd=np.linalg.norm(d['obs'][i,t,7:10]); ok=(gd<.06) and (not d['is_success'][i,t]); g=False
        else: 
            t=r.integers(150,499); ok=d['is_success'][i,t]; g=True
        if ok: out.append((d['obs'][i,t],g,True))
    return out
cfg=[(50,0),(50,1),(50,3),(75,0),(75,3)]
for ph in ('approach','near','lifted'):
    S_=states(tr,ph,40)
    G=table(W,S_,cfg,'train '+ph)
    K=np.median([x[0] for x in G],0); Kv=np.median([x[1] for x in G],0)
    ev=[np.linalg.eigvals(x[0]) for x in G]
    print('   median most-negative re eig K',np.median([e.real.min() for e in ev]),' max re',np.median([e.real.max() for e in ev]),' |K| norm',np.median([np.linalg.norm(x[0],2) for x in G]),'|Kv|',np.median([np.linalg.norm(x[1],2) for x in G]),'|Ka|',np.median([np.linalg.norm(x[2],2) for x in G]), 'unsat joints',np.mean([(np.abs(x[0]).sum(1)>0).sum() for x in G]))
for ph in ('near','lifted'):
    table(W,states(te,ph,40),cfg,'target '+ph)
```