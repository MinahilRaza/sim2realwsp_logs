HYPOTHESIS: The target adds a pure, constant 3-step (0.15 s) action delay, and the policy's closed-loop feedback gain, tolerable at zero delay, gives a sustained limit cycle that shakes the grasp loose or prevents it.

The forward kinematics match the recorded eef positions to 0.05 mm and 0.03 deg, so I can build consistent perturbed observations. joint_acc is the end-of-step acceleration, 50(q_{t-1}+0.05a−q_t)−14.14v, so it carries the last executed action. Next I will compute the total 7x7 gains Kq, Kv and Ka by finite differences at recorded states in several phases, including the cos, sin, eef and quaternion channels. With those I will form the linear loop matrix with delay d and compare its spectral radius and the frequency of the dominant mode with the measured oscillation spectrum. If a d=3 eigenvalue pair sits well outside the unit circle near the measured oscillation period, that confirms the hypothesis.

```python
def rebuild(base,q,v,acc,held=False):
    """obs rows from base rows with new joint state; consistent FK-derived channels. Cube fixed unless held"""
    o=np.array(base,float).copy(); q=np.atleast_2d(q);v=np.atleast_2d(v);acc=np.atleast_2d(acc)
    p,Rm=fk(q); eef=BASE+p+np.einsum('nij,j->ni',Rm,TOOL)
    p0,_=fk(base[:,JP]); _,R0=fk(base[:,JP]); eef0=BASE+p0+np.einsum('nij,j->ni',R0,TOOL)
    de=eef-eef0
    o[:,JP]=q;o[:,17:24]=np.cos(q);o[:,24:31]=np.sin(q);o[:,JV]=v;o[:,JA]=acc
    o[:,45:48]=base[:,45:48]+de
    if held: o[:,0:3]=base[:,0:3]+de
    else: o[:,7:10]=base[:,7:10]-de
    for nm,sl in [('eef',slice(48,52)),('site',slice(52,56))]:
        Q0=(R.from_matrix(R0)*OFF[nm]); Q1=(R.from_matrix(Rm)*OFF[nm])
        o[:,sl]=(Q1*Q0.inv()*R.from_quat(base[:,sl])).as_quat()
        sg_=np.sign((o[:,sl]*base[:,sl]).sum(1,keepdims=True)); o[:,sl]*=sg_
    return o
def fwd(W,o): return policy_forward(W,o)[5]
def gains(W,base,held=False,e=1e-3):
    """unclipped output gains at one state: returns Kq,Kv,Ka (8x7)"""
    q,v,a=base[:,JP],base[:,JV],base[:,JA]; n=len(base); K=[]
    for which,eps in [(0,e),(1,e*5),(2,e*20)]:
        M=np.zeros((n,8,7))
        for j in range(7):
            s=[q.copy(),v.copy(),a.copy()];s2=[q.copy(),v.copy(),a.copy()]
            s[which][:,j]+=eps;s2[which][:,j]-=eps
            M[:,:,j]=(fwd(W,rebuild(base,*s,held))-fwd(W,rebuild(base,*s2,held)))/(2*eps)
        K.append(M)
    return K
I=np.eye(7)
def loopmat(Kq,Kv,Ka,d):
    """state: q,v,acc, delayed actions buffer d. q'=q+dt*E v + bq a ; v'=av v+bv a; acc'=50(q+.05a-q')-2w v'"""
    nx=21; n=nx+7*d; A=np.zeros((n,n))
    def rows(): return A
    # input map
    Aq=np.hstack([I,aq*I,0*I]); Av=np.hstack([0*I,av*I,0*I]); Aa=50*(np.hstack([I,0*I,0*I])-Aq)-2*w*Av
    B=np.vstack([bq*I,bv*I,(50*(.05-bq)-2*w*bv)*I])
    K=np.hstack([Kq,Kv,Ka])
    F=np.vstack([Aq,Av,Aa])
    if d==0: return F+B@K
    A[:nx,:nx]=F; A[:nx,nx+7*(d-1):]=B
    A[nx:nx+7,:nx]=K
    for i in range(1,d): A[nx+7*i:nx+7*i+7,nx+7*(i-1):nx+7*i]=np.eye(7)
    return A
def spec(A,k=4):
    ev=np.linalg.eigvals(A); ev=ev[np.argsort(-np.abs(ev))]
    ev=ev[ev.imag>=-1e-12][:k]; return [(round(abs(z),3),round(2*np.pi/abs(np.angle(z)),1) if abs(np.angle(z))>1e-3 else np.inf) for z in ev]
Wo=current_weights(); o=T['obs']
for nm,ts,held in [('reach t30',30,False),('reach t50',50,False),('near t75',75,False),('hold t250',250,True),('hold t400',400,True)]:
    b=o[[0,3,4,10,20,50,70],ts]; Kq,Kv,Ka=gains(Wo,b,held)
    print(nm,'\n diag Kq',Kq[:,:7].diagonal(axis1=1,axis2=2).mean(0),'diag Kv',Kv[:,:7].diagonal(axis1=1,axis2=2).mean(0),'diag Ka',Ka[:,:7].diagonal(axis1=1,axis2=2).mean(0))
    print(' sv Kq',np.linalg.svd(Kq[:,:7].mean(0))[1].round(1),'sv Kv',np.linalg.svd(Kv[:,:7].mean(0))[1].round(2),'sv Ka',np.linalg.svd(Ka[:,:7].mean(0))[1].round(3))
    for d in (0,1,3): print('  d',d,'spec(first 2 states)',[spec(loopmat(Kq[i,:7],Kv[i,:7],Ka[i,:7],d)) for i in range(2)])
# measured oscillation spectrum, hold phase
def domper(o,a,s,e,j):
    x=a[e,150:450,j]-a[e,150:450,j].mean();F=np.abs(np.fft.rfft(x*np.hanning(300)))**2;return 1/np.fft.rfftfreq(300)[1+np.argmax(F[1:])]
print('dominant action period (steps) by joint, median over ep: T',[np.median([domper(oT,aT,0,e,j) for e in range(20)]).round(1) for j in range(7)],'G',[np.median([domper(oG,aG,0,e,j) for e in range(20)]).round(1) for j in range(7)])
```