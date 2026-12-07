HYPOTHESIS: The 2-step action delay (plus halved stiffness) turns the policy's strong velocity-damping feedback (da/dv down to -11 per rad/s on joints 0, 2, 4, 6, giving one-step self-loop gains of -0.4 to -1.0 and period-2 dither in training) into delayed damping. Delayed damping drives the slow limit-cycle wobble seen in the target (period about 12 steps), which together with the early, high grasp causes low holds, slips and missed grasps.

The Jacobians show where the fast loop lives. The policy's own-joint velocity feedback is large on joints 0, 2, 4 and 6 (da/dv = -5 to -11), and in training it gives one-step loop gains of -0.5 to -1.0, which is exactly the period-2 dither observed. The acceleration pathway is smaller (|gain| ≤ 0.28). These are the joints whose actions oscillate most in the target. To test the mechanism quantitatively and get a model for evaluating candidate edits offline, I'll build a linearized closed-loop model. It combines the fitted per-joint impedance dynamics (training: kp 50, kd 14.1, no delay; target: kp 25, kd 10, delay 2, including the joint_acc observation) with the policy's finite-difference Jacobian at recorded hold states. The position perturbations are propagated through all derived fields with the fitted kinematic maps, with the cube moving with the gripper during hold. If the model gives a stable, Nyquist-frequency dither for training and a weakly damped or unstable mode near 0.08 cycles/step for the target, the mechanism is confirmed and the model becomes my offline check for edits.

```python
def kin_fit(field, data_list):
    X=[];Y=[]
    for d in data_list:
        ob=d['obs'].astype(np.float64); q=ob[:,:,10:17]; f=ob[:,:,field]
        X.append((q[:,2:]-q[:,:-2]).reshape(-1,7)); Y.append((f[:,2:]-f[:,:-2]).reshape(-1,f.shape[-1]))
    X=np.concatenate(X); Y=np.concatenate(Y); J,*_=np.linalg.lstsq(X,Y,rcond=None); return J
Jeef=kin_fit(F['eef_pos'],[tr,tg]); Jquat=kin_fit(F['eef_quat'],[tr,tg]); Jqs=kin_fit(F['eef_quat_site'],[tr,tg])
def C_matrices(o, phase):
    q=o[10:17]
    Cq=np.zeros((60,7)); Cv=np.zeros((60,7)); Ca=np.zeros((60,7))
    Cq[10:17]=np.eye(7); Cq[17:24]=np.diag(-np.sin(q)); Cq[24:31]=np.diag(np.cos(q))
    Cq[45:48]=Jeef.T; Cq[48:52]=Jquat.T; Cq[52:56]=Jqs.T
    if phase=='hold': Cq[0:3]=Jeef.T          # cube moves with gripper, g2c const
    else: Cq[7:10]=-Jeef.T                     # cube static
    Cv[31:38]=np.eye(7); Ca[38:45]=np.eye(7)
    return Cq,Cv,Ca
def policy_jac_dirs(W, o, C, h):
    # central finite differences of unclipped output along columns of C (raw obs units)
    O=np.repeat(o[None],2*C.shape[1],0)
    for k in range(C.shape[1]):
        O[2*k]+=h*C[:,k]; O[2*k+1]-=h*C[:,k]
    P=pre_out(W,O)
    return np.stack([(P[2*k]-P[2*k+1])/(2*h) for k in range(C.shape[1])],1)[:7]  # 7 joint actions x dirs
def closed_loop(Jq,Jv,Ja,kp,kd,c,d):
    Phi=expm(np.array([[0,1],[-kp,-kd]])*0.05); f00,f01,f10,f11=Phi[0,0],Phi[0,1],Phi[1,0],Phi[1,1]
    n=7; I=np.eye(n); Z=np.zeros((n,n))
    # state x=[q,v,acc,a_{t-1},...,a_{t-d}] ; a_t = Jq q + Jv v + Ja acc
    K=np.hstack([Jq,Jv,Ja])
    nb=d; N=3*n+nb*n
    A=np.zeros((N,N))
    # applied action at step t: a_{t-d} (if d==0, a_t = K x)
    if d==0: app=np.hstack([K,np.zeros((n,nb*n))])
    else: app=np.zeros((n,N)); app[:,3*n+(d-1)*n:3*n+d*n]=I
    delta=0.05*c*app
    vsel=np.zeros((n,N)); vsel[:,n:2*n]=I; qsel=np.zeros((n,N)); qsel[:,:n]=I
    A[0:n]=qsel+(1-f00)*delta+f01*vsel
    A[n:2*n]=-f10*delta+f11*vsel
    eT=-f00*delta+f01*vsel
    A[2*n:3*n]=-kp*eT-kd*A[n:2*n]
    if d>0:
        A[3*n:4*n]=np.hstack([K,np.zeros((n,nb*n))])
        for b in range(1,d): A[3*n+b*n:3*n+(b+1)*n]=np.eye(N)[3*n+(b-1)*n:3*n+b*n]
    return A
def eig_summary(A):
    ev=np.linalg.eigvals(A); i=np.argmax(np.abs(ev)); return np.abs(ev[i]), abs(np.angle(ev[i]))/(2*np.pi)
rng=np.random.default_rng(0)
def analyze(W, d_states, phase, plants, nsamp=150):
    idx=rng.choice(len(d_states), nsamp, replace=False); res={k:[] for k in plants}
    for i in idx:
        o=d_states[i]; Cq,Cv,Ca=C_matrices(o,phase)
        Jq=policy_jac_dirs(W,o,Cq,1e-3); Jv=policy_jac_dirs(W,o,Cv,1e-3); Ja=policy_jac_dirs(W,o,Ca,1e-2)
        for k,(kp,kd,c,d) in plants.items():
            res[k].append(eig_summary(closed_loop(Jq,Jv,Ja,kp,kd,c,d)))
    return {k:np.array(v) for k,v in res.items()}
plants={'train':(50,2*np.sqrt(50),1.0,0),'target':(25,10.0,1.0,2),'delay_only':(50,2*np.sqrt(50),1.0,2),'kp25_only':(25,10.0,1.0,0)}
Shold_tr=phase_states(tr,range(40),'hold'); Shold_tg=phase_states(tg,range(20),'hold')
for nm,S in [('hold states(train)',Shold_tr),('hold states(target)',Shold_tg)]:
    R=analyze(Worig,S,'hold',plants)
    print(nm, {k:(np.median(v[:,0]).round(3), np.median(v[:,1]).round(3), (v[:,0]>1).mean().round(2)) for k,v in R.items()}, '(median |lam|, freq cyc/step, frac unstable)')
```