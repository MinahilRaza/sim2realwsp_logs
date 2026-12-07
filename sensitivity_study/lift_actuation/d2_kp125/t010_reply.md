HYPOTHESIS: a 2-step action delay plus a ~1.25x stiffer joint controller turns the policy's high-gain feedback loop into slow period 8–11 limit cycles that spoil the approach, the grasp timing and the hold.

The remembered Panda kinematics are verified against the data: position rms 0.05 mm, orientation within 0.0007 rad, tool offset 0.0966 m. I can therefore compute exactly how every geometric input changes with the joints. Now I compute the total feedback gains of the policy per phase: K_q through all geometry inputs, K_v and K_c for velocity and acceleration. I average them over smoothed states and compute the closed-loop eigenvalues for (a) delay 0 with the training response and (b) delay 2 with the target response. If (a) is close to a period-2 mode and (b) has growing modes with period about 8, the hypothesis is confirmed, and I have a tool to design the anticipation edit.

```python
BASE=b[3:].copy(); TOOL=b[:3].copy()
def geom(q):
    F=fk(q); R=Ro.from_matrix(F[:,:3,:3]); p=F[:,:3,3]+np.einsum('nij,j->ni',F[:,:3,:3],TOOL)+BASE
    return p,(R*mq).as_quat(),(R*ms).as_quat(),R
def canon(qn,ref): 
    s=np.sign((qn*ref).sum(1,keepdims=True)); return qn*s
def perturb_q(obs,dq,held=False):
    """obs with joints shifted by dq (n,7), all geometry inputs consistent; held: cube moves with the hand"""
    o=obs.astype(float).copy(); q0=o[:,10:17]; q1=q0+dq
    p0,e0,s0,R0=geom(q0); p1,e1,s1,R1=geom(q1)
    o[:,10:17]=q1; o[:,17:24]+=np.cos(q1)-np.cos(q0); o[:,24:31]+=np.sin(q1)-np.sin(q0)
    o[:,45:48]+=p1-p0
    o[:,48:52]+=canon(e1,o[:,48:52])-canon(e0,o[:,48:52]); o[:,52:56]+=canon(s1,o[:,52:56])-canon(s0,o[:,52:56])
    if held:
        Rrel=R1*R0.inv(); c=p1+Rrel.apply(o[:,0:3]-p0); o[:,0:3]=c
        cq=(Rrel*Ro.from_quat(o[:,3:7])).as_quat(); o[:,3:7]=canon(cq,o[:,3:7]); o[:,7:10]=o[:,0:3]-o[:,45:48]
    else: o[:,7:10]-= (p1-p0)
    return o
def gains(Wt,obs,held=False,eps=2e-3,raw=False):
    f=(lambda o: policy_forward(Wt,o)[5]) if raw else (lambda o: np.clip(policy_forward(Wt,o)[5],-1,1))
    n=len(obs); Kq=np.zeros((n,8,7));Kv=np.zeros((n,8,7));Kc=np.zeros((n,8,7))
    for j in range(7):
        d=np.zeros((n,7)); d[:,j]=eps
        Kq[:,:,j]=(f(perturb_q(obs,d,held))-f(perturb_q(obs,-d,held)))/(2*eps)
        for K,off,h in ((Kv,31,1e-2),(Kc,38,0.1)):
            op=obs.astype(float).copy(); om=op.copy(); op[:,off+j]+=h; om[:,off+j]-=h
            K[:,:,j]=(f(op)-f(om))/(2*h)
    return Kq,Kv,Kc
# response coefficients: robust medians over well-excited joints
js=[0,2,3,4,5]
RT={k:np.median([rt[j][i][m] for j in js]) for k,(i,m) in dict(Dv=(0,0),G=(0,1),Hv=(1,0),Ha=(1,1),Cv=(2,0),Ca=(2,1)).items()}
RG={k:np.median([rg[j][i][m] for j in js]) for k,(i,m) in dict(Dv=(0,0),G=(0,1),Hv=(1,0),Ha=(1,1),Cv=(2,0),Ca=(2,1)).items()}
print('train resp',RT,'\ntarget resp',RG)
def closed_eigs(Kq,Kv,Kc,R,delay):
    n=7; I=np.eye(n); N=3*n+delay*n; M=np.zeros((N,N))
    A=np.block([[I,R['Hv']*I,0*I],[0*I,R['Dv']*I,0*I],[0*I,R['Cv']*I,0*I]]); B=np.vstack([R['Ha']*I,R['G']*I,R['Ca']*I]); K=np.hstack([Kq,Kv,Kc])
    M[:21,:21]=A
    if delay==0: M=A+B@K; 
    else:
        M[:21,21+(delay-1)*n:21+delay*n]=B      # oldest pending action acts now
        M[21:28,:21]=K
        for d in range(1,delay): M[21+d*n:21+(d+1)*n,21+(d-1)*n:21+d*n]=I
    return np.linalg.eigvals(M)
def top(ev,k=6):
    ev=ev[np.argsort(-np.abs(ev))]; ev=ev[ev.imag>=-1e-12][:k]
    return ' '.join('%.3f(T=%s)'%(abs(e),'%.1f'%(2*np.pi/abs(np.angle(e))) if abs(np.angle(e))>1e-6 else 'inf') for e in ev)
def smooth(ob): 
    s=ob.copy(); s[:,1:-1]=(ob[:,:-2]+2*ob[:,1:-1]+ob[:,2:])/4; return s
trs=smooth(tr['obs']); tas=smooth(T)
PH=dict(reach=(trs[::4,20:50:15].reshape(-1,60),False),pregrasp=(trs[::4,60:82:10].reshape(-1,60),False),hold=(trs[::4][:, 150:300:60].reshape(-1,60),True),
        t_reach=(tas[:,20:50:8].reshape(-1,60),False),t_hold=(tas[:,150:400:30][tas[:,150:400:30,2]>0.835],True))
def loopreport(Wt,verbose=True):
    for nm,(o,h) in PH.items():
        K=[k.mean(0)[:7] for k in gains(Wt,o,h)]
        print('%-9s train d0: %s\n          target d2: %s'%(nm,top(closed_eigs(*K,RT,0)),top(closed_eigs(*K,RG,2))))
loopreport(weights)
K=[k.mean(0)[:7] for k in gains(weights,PH['reach'][0])]
print('Kq diag',np.diag(K[0]),'\nKv diag',np.diag(K[1]),'\nKc diag',np.diag(K[2])); print('Kq\n',K[0]); print('Kv\n',K[1]); print('Kc\n',K[2])
```