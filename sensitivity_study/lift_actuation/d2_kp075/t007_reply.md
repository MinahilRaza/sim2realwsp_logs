HYPOTHESIS: The target has a 2-step action delay plus a softer arm controller (kp ≈ 37.5 with critical damping instead of kp = 50). The high-gain joint_vel/joint_acc feedback turns this into oscillation, causing early/misaligned closing, premature lifting, and opening while holding.

The acc model gives kp ≈ 38 and kd ≈ 12.7 in target vs 51 and 15 in training, the same ratio in free motion and while holding, so there is no payload or slip change (hold slip is even smaller in target). In the failed grasps the gripper begins to close at 25-40 mm above the cube and the eef turns upward before the fingers have closed. The y offset also wobbles by ±10 mm, which training does not show. Next I run a linear loop analysis. It uses a kinematic model fitted to the data (quadratic eef/quat vs q), finite-difference policy gains at recorded approach/grasp/hold states, and the identified arm model with delay. If the closed-loop spectral radius is >1 only in the target and acc/vel feedback carries the unstable mode, the diagnosis is confirmed and the lead/attenuation edits become concrete.

```python
# kinematic models from data: quadratic regression of features on q (data model only)
from itertools import combinations_with_replacement as cwr
allO=np.concatenate([tr['obs'].reshape(-1,60),ta['obs'].reshape(-1,60)])
q0=tr['obs'][:,40:110,10:17].reshape(-1,7).mean(0)
def feats(dq): 
    c=[np.ones(len(dq))]+[dq[:,i] for i in range(7)]+[dq[:,i]*dq[:,j] for i,j in cwr(range(7),2)]
    return np.stack(c,1)
rs=np.random.RandomState(0); idx=rs.choice(len(allO),15000,replace=False); S=allO[idx]
T=np.concatenate([S[:,45:48],S[:,48:52],S[:,52:56]],1)
C=np.linalg.lstsq(feats(S[:,10:17]-q0),T,rcond=None)[0]
print('kin fit rms',np.sqrt(((feats(S[:,10:17]-q0)@C-T)**2).mean(0)))
def Jac(q): # (11,7) at q
    dq=q-q0; J=C[1:8].copy().T
    k=8
    for i,j in cwr(range(7),2):
        J[:,i]+=C[k]*dq[j]; J[:,j]+=C[k]*dq[i]; k+=1
    return J
J0=Jac(q0); print('J eef at q0\n',J0[:3])
sd=np.sqrt(NORM['obs_var']+NORM['epsilon'])
def featJ(q,held):
    """d obs / d q (60,7) through the kinematics"""
    D=np.zeros((60,7)); J=Jac(q); D[10:17]=np.eye(7); D[17:24]=np.diag(-np.sin(q)); D[24:31]=np.diag(np.cos(q)); D[45:48]=J[:3]; D[48:52]=J[3:7]; D[52:56]=J[7:11]
    if held: D[0:3]=J[:3]
    else: D[7:10]=-J[:3]
    return D
def pol_gain(W,o):
    """finite-difference pre-clip action gain w.r.t. raw obs; saturated action rows set to 0"""
    h=1e-4*sd; X=np.repeat(o[None],121,0)
    for k in range(60): X[1+k,k]+=h[k]; X[61+k,k]-=h[k]
    y=policy_forward(W,X)[5]; K=((y[1:61]-y[61:])/(2*h[:,None])).T
    sat=(np.abs(y[0])>1); K[sat]=0
    return K
def plant(kp,dt=.05):
    w=np.sqrt(kp); e=np.exp(-w*dt)
    # x=q-target, x0=-.05u ; q1 = target + x(dt)
    Qq=1; Qv=dt*e; Qu=.05*(1-(1+w*dt)*e); Vv=(1-w*dt)*e; Vu=.05*w*w*dt*e
    # acc1 = -kp*(q1-target) -2w v1
    Au=kp*.05*(1+w*dt)*e-2*w*Vu; Av=-kp*Qv-2*w*Vv
    return Qv,Qu,Vv,Vu,Av,Au
def rho(W,o,held,kp,delay,lead=None):
    K=pol_gain(W,o); D=featJ(o[10:17],held)
    Kq=(K@D)[:7]; Kv=K[:7,31:38]; Ka=K[:7,38:45]
    Qv,Qu,Vv,Vu,Av,Au=plant(kp); n=7
    I=np.eye(7); Z=np.zeros((7,7)); N=3+max(delay,1) if delay else 3
    # state: q,v,acc, a_{t-1}..a_{t-delay}
    nb=3+delay; M=np.zeros((7*nb,7*nb))
    a_row=np.zeros((7,7*nb)); a_row[:,:7]=Kq; a_row[:,7:14]=Kv; a_row[:,14:21]=Ka
    u=np.zeros((7,7*nb)); 
    if delay: u[:,7*(3+delay-1):7*(3+delay)]=I
    else: u=a_row
    M[:7,:7]=I; M[:7,7:14]=Qv*I; M[:7]+=Qu*u
    M[7:14,7:14]=Vv*I; M[7:14]+=Vu*u
    M[14:21,7:14]=Av*I; M[14:21]+=Au*u
    if delay:
        M[21:28]=a_row
        for d in range(1,delay): M[21+7*d:28+7*d,21+7*(d-1):28+7*(d-1)]=I
    ev=np.linalg.eigvals(M); k=np.argmax(np.abs(ev)); 
    return np.abs(ev[k]),ev[k]
print('plant kp50',plant(50)); print('plant kp37.5',plant(37.5))
def scan(W,states,held,kp,delay):
    r=[rho(W,o,held,kp,delay) for o in states]; ab=np.array([x[0] for x in r]); per=np.array([ (2*np.pi/abs(np.angle(x[1])) if abs(np.angle(x[1]))>1e-3 else 0) for x in r])
    return np.median(ab),np.percentile(ab,90),np.median(per[ab>1]) if (ab>1).any() else 0,(ab>1.0).mean()
Wo={k:load_original(k) for k in SHAPES}
rs=np.random.RandomState(1)
ap=tr['obs'][:,30:75].reshape(-1,60); ap=ap[rs.choice(len(ap),60,replace=False)]
gr=tr['obs'][:,78:100].reshape(-1,60); gr=gr[rs.choice(len(gr),60,replace=False)]
ho=tr['obs'][:,150:][tr['obs'][:,150:,2]>.84]; ho=ho[rs.choice(len(ho),60,replace=False)]
for nm,S_,held in [('approach',ap,False),('grasp',gr,False),('hold',ho,True)]:
    print(nm,'train kp50 d0',scan(Wo,S_,held,50,0),' kp37.5 d0',scan(Wo,S_,held,37.5,0),' kp50 d2',scan(Wo,S_,held,50,2),' target',scan(Wo,S_,held,37.5,2))
```