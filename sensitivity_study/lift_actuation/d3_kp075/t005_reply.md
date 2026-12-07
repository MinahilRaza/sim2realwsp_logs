HYPOTHESIS: A 3-step (150 ms) action delay plus 0.75× controller stiffness (kp 37.5) makes the policy's high-gain proportional, velocity and acceleration feedback on joints 0, 2, 4 and 6 unstable, so the arm limit-cycles with saturated actions and the gripper command chatters, and the grasp closes off-centre or opens again.

Run 4 shows the mechanism clearly. In train the cruise phase (t=18–80) has nearly constant actions with a0, a2, a4, a6 close to 0. In the target the same phase has those joints swinging between ±1, while a1 and a3 stay saturated as intended. The gripper closes to 0.014 and reopens while 3–6 cm away from the cube. To choose a principled edit I need to know which feedback path (position, velocity or acceleration inputs) carries the unstable loop gain. I will compute the analytic local Jacobian of the policy (K = W2·D1·W1·D0·W0) at recorded states, map it to joint position, velocity and acceleration using a finite-difference kinematic Jacobian from Panda FK (remembered DH parameters, checked here against recorded eef_pos), and compute closed-loop eigenvalues with the train plant and with the target plant. If the hypothesis is right, the spectral radius should be below 1 in train and above 1 in target, with a mode period close to the observed oscillation.

```python
from scipy.spatial.transform import Rotation as Rot
NORM_ = NORM if isinstance(NORM,dict) else dict(NORM)
mean=np.asarray(NORM_['obs_mean'],float); var=np.asarray(NORM_['obs_var'],float); eps=float(NORM_['epsilon']); clipo=float(NORM_['clip_obs'])
std=np.sqrt(var+eps)
for f,s in F.items(): print(f,'std',std[s])
# Panda FK with DH (a,alpha,d) Craig convention  (remembered values; checked below)
def fk(q):
    d=[0.333,0,0.316,0,0.384,0,0]; a=[0,0,0,0.0825,-0.0825,0,0.088]; al=[0,-np.pi/2,np.pi/2,np.pi/2,-np.pi/2,np.pi/2,np.pi/2]
    T=np.eye(4)
    for i in range(7):
        ca,sa=np.cos(al[i]),np.sin(al[i]); c,s=np.cos(q[i]),np.sin(q[i])
        T=T@np.array([[c,-s,0,a[i]],[s*ca,c*ca,-sa,-d[i]*sa],[s*sa,c*sa,ca,d[i]*ca],[0,0,0,1]])
    return T
rng=np.random.RandomState(0)
samp=rng.choice(100*500,400,replace=False)
Qs=OTa[:,:,F['joint_pos']].reshape(-1,7)[samp]; Es=OTa[:,:,F['eef_pos']].reshape(-1,3)[samp]
Ts=np.array([fk(q) for q in Qs])
# eef = base + p + R[:,2]*off  -> regress
Xr=np.zeros((400*3,4)); yr=Es.reshape(-1)-Ts[:,:3,3].reshape(-1)
for i in range(400):
    Xr[3*i:3*i+3,:3]=np.eye(3); Xr[3*i:3*i+3,3]=Ts[i,:3,2]
c,res,_,_=np.linalg.lstsq(Xr,yr,rcond=None); print('base, tool offset',c,'max resid',np.abs(yr-Xr@c).max())
base,toff=c[:3],c[3]
def eefp(q): T=fk(q); return base+T[:3,3]+toff*T[:3,2]
# quats: check relation R_fk vs recorded quats
for f in ['eef_quat','eef_quat_site']:
    qs=OTa[:,:,F[f]].reshape(-1,4)[samp]; Rm=Rot.from_quat(qs).as_matrix()
    rel=np.einsum('nji,njk->nik',Ts[:,:3,:3],Rm); print(f,'rel mean\n',rel.mean(0).round(4),'std max',rel.std(0).max(), 'sign w pattern', qs.mean(0))
def rq(a0,Rrel): pass
def getRel(f):
    qs=OTa[:,:,F[f]].reshape(-1,4)[samp]; Rm=Rot.from_quat(qs).as_matrix()
    return np.einsum('nji,njk->nik',Ts[:,:3,:3],Rm).mean(0)
Rrel={f:getRel(f) for f in ['eef_quat','eef_quat_site']}
def dobs_dq(o,grasped=False,h=1e-4):
    """d obs(raw)/d q (60x7) by finite differences of FK, evaluated at observation o"""
    q=o[F['joint_pos']]; D=np.zeros((60,7))
    def feats(q):
        f=np.zeros(60); f[F['joint_pos']]=q; f[F['joint_pos_cos']]=np.cos(q); f[F['joint_pos_sin']]=np.sin(q)
        T=fk(q); p=base+T[:3,3]+toff*T[:3,2]; f[F['eef_pos']]=p
        for k_ in ['eef_quat','eef_quat_site']:
            U,_,Vt=np.linalg.svd(Rrel[k_]); R=T[:3,:3]@(U@Vt); qq=Rot.from_matrix(R).as_quat()
            if qq@o[F[k_]]<0: qq=-qq
            f[F[k_]]=qq
        if grasped: f[F['cube_pos']]=p
        else: f[F['gripper_to_cube_pos']]=-p
        return f
    for j in range(7):
        dq=np.zeros(7); dq[j]=h; D[:,j]=(feats(q+dq)-feats(q-dq))/(2*h)
    return D
def polJ(W,o):
    x,p0,h0,p1,h1,out=[np.asarray(v,float).reshape(-1) for v in policy_forward(W,o[None])]
    K=(np.asarray(W['W2'],float)*(1-h1**2))@(np.asarray(W['W1'],float)*(1-h0**2))@np.asarray(W['W0'],float)
    K=K*(np.abs(x)<clipo)[None]/std
    return K, out
def plant(kp,dt=0.05):
    w=np.sqrt(kp); E=np.exp(-w*dt); t=dt
    # e(0)=.05a, e'(0)=-v ; e=(A+Bt)E, A=.05a, B=-v+wA
    def resp(a,v):
        A=.05*a; B=-v+w*A; e=(A+B*t)*E; ed=(B-w*(A+B*t))*E
        return np.array([A-e,-ed,w*w*e+2*w*ed])
    return resp(1,0),resp(0,1)     # [dq,v,acc] per unit a, per unit v
print('train plant (a),(v):',plant(50.),' target plant:',plant(37.5))
def closedloop(K,out,D,kp,delay,sat=True):
    Kq=K[:7]@D; Kv=K[:7,F['joint_vel']]; Ka=K[:7,F['joint_acc']]
    if sat:
        m=(np.abs(out[:7])<1.0).astype(float)[:,None]; Kq,Kv,Ka=Kq*m,Kv*m,Ka*m
    ba,bv=plant(kp); n=21; I=np.eye(7)
    As=np.zeros((21,21)); As[:7,:7]=I; As[:7,7:14]=bv[0]*I; As[7:14,7:14]=bv[1]*I; As[14:,7:14]=bv[2]*I
    Bs=np.zeros((21,7)); Bs[:7]=ba[0]*I; Bs[7:14]=ba[1]*I; Bs[14:]=ba[2]*I
    Kk=np.hstack([Kq,Kv,Ka])
    N=21+7*delay; M=np.zeros((N,N)); M[:21,:21]=As
    if delay==0: M[:21,:21]+=Bs@Kk
    else:
        M[:21,21:28]=Bs
        for i in range(delay-1): M[21+7*i:28+7*i,28+7*i:35+7*i]=I
        M[21+7*(delay-1):,:21]=Kk
    return np.linalg.eigvals(M),(Kq,Kv,Ka)
rows=[]
for e in [1,14,25]:
    for t in [20,40,60,75,100,120]:
        o=OTa[e,t]; K,out=polJ(W,o); g=t>=95; D=dobs_dq(o,g)
        ev0,(Kq,Kv,Ka)=closedloop(K,out,D,50.,0); ev3,_=closedloop(K,out,D,37.5,3); evd,_=closedloop(K,out,D,50.,3); evg,_=closedloop(K,out,D,37.5,0)
        m=ev3[np.argmax(np.abs(ev3))]
        print('ep',e,'t',t,'rho train %.3f | kp only %.3f | delay only %.3f | target %.3f period %.1f steps'%(np.abs(ev0).max(),np.abs(evg).max(),np.abs(evd).max(),np.abs(m),2*np.pi/max(abs(np.angle(m)),1e-6)))
o=OTa[14,50]; K,out=polJ(W,o); D=dobs_dq(o)
print('Kq diag',np.diag(K[:7]@D),'\nKv diag',np.diag(K[:7,F['joint_vel']]),'\nKa diag',np.diag(K[:7,F['joint_acc']]),'\nK_grip on q',K[7]@D,'v',K[7,F['joint_vel']],'a',K[7,F['joint_acc']])
```