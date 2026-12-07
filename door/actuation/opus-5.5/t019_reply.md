HYPOTHESIS: The target's 2-step action latency combined with a half-stiffness servo (kp≈25) turns the policy's strong joint-velocity/acceleration damping feedback into a lightly damped or unstable ~8-step oscillation. That disrupts the handle turn and the gripper. The halved servo stiffness separately halves the torque each output commands.

The kinematic Jacobians are well determined from the data (eef_pos R² 0.92–1.0, quaternions 0.72–1.0). The observed joint_acc behaves like a scaled velocity difference: acc_{t+1} ≈ 12·(v_{t+1} − v_t) plus a small servo-error term, in both environments. So the acc input is effectively a derivative of velocity. I'll now assemble the linearized closed-loop model. At each sampled turn-phase state the policy Jacobian comes from finite differences, with saturated outputs given zero gain and q perturbations propagated to cos/sin and eef pose. The plant is the exact per-joint servo (training: kp 50, kd 14.1, no delay; target: kp 25, kd 10, 2-step delay), and acc = 12·Δv. I'll compute closed-loop eigenvalues per state. The prediction to test: training states show a stable negative-real (period-2) mode and no slow oscillation. The target model shows an oscillatory mode of period ≈8 at or beyond |λ|≈1 for a substantial fraction of states. That would reproduce the observed spectra and confirm the mechanism.

```python
from scipy.linalg import expm
def servo_mats(kp,kd,T=0.05,scale=0.05):
    Phi=expm(np.array([[0,1],[-kp,-kd]])*T)
    # state (e,v) with e=q-goal; goal=q_t+scale*u -> e0=-scale*u, v0=v
    # q_{t+1}-q_t = e_T - e0 ; v_{t+1}
    dq_u = -scale*(Phi[0,0]-1); dq_v = Phi[0,1]
    dv_u = -scale*Phi[1,0]*(-1)  # v_T = Phi10*e0 + Phi11*v0 ; e0=-scale u
    dv_u = -scale*Phi[1,0]; vv = Phi[1,1]
    return dq_u,dq_v,dv_u,vv
print('train servo',np.round(servo_mats(50,14.14),4),' target servo',np.round(servo_mats(25,10),4))
KAPPA=12.0
def policy_jac(W, X, ph='turn', dq=1e-3, dvv=1e-3):
    """returns per-state Jacobians Kq (N,8,7), Kv, Kacc in raw units, with clip derivative"""
    J_pos,_=KJ[ph]['eef_pos']; J_q,_=KJ[ph]['eef_quat']; J_qs,_=KJ[ph]['eef_quat_site']
    base=policy_forward(W,X)[5]; unsat=(np.abs(base)<1).astype(float)
    N=len(X); Kq=np.zeros((N,8,7)); Kv=np.zeros((N,8,7)); Ka=np.zeros((N,8,7))
    for j in range(7):
        Xp=X.copy(); q=X[:,14+j]
        Xp[:,14+j]+=dq; Xp[:,21+j]=np.cos(q+dq); Xp[:,28+j]=np.sin(q+dq)
        Xp[:,49:52]+=J_pos[:,j]*dq; Xp[:,52:56]+=J_q[:,j]*dq; Xp[:,56:60]+=J_qs[:,j]*dq
        Xp[:,10:13]-=J_pos[:,j]*dq; Xp[:,7:10]-=J_pos[:,j]*dq
        Kq[:,:,j]=(policy_forward(W,Xp)[5]-base)/dq*unsat
        Xp=X.copy(); Xp[:,35+j]+=dvv; Kv[:,:,j]=(policy_forward(W,Xp)[5]-base)/dvv*unsat
        Xp=X.copy(); Xp[:,42+j]+=0.01; Ka[:,:,j]=(policy_forward(W,Xp)[5]-base)/0.01*unsat
    return Kq,Kv,Ka
def closed_loop_eigs(Kq,Kv,Ka,kp,kd,delay,gain=1.0):
    dq_u,dq_v,dv_u,vv=servo_mats(kp,kd)
    n=7; nx=3*n+delay*n
    eig_list=[]
    for i in range(len(Kq)):
        A=np.zeros((nx,nx))
        # policy action a = Kq q + (Kv+KAPPA Ka) v - KAPPA Ka vp  (arm rows only), times gain
        Pa=np.zeros((n,nx)); Pa[:,0:n]=Kq[i,:7]; Pa[:,n:2*n]=Kv[i,:7]+KAPPA*Ka[i,:7]; Pa[:,2*n:3*n]=-KAPPA*Ka[i,:7]; Pa*=gain
        # applied u
        if delay==0: U=Pa
        else:
            U=np.zeros((n,nx)); U[:,3*n+(delay-1)*n:3*n+delay*n]=np.eye(n)
        I=np.eye(n)
        A[0:n,0:n]=I; A[0:n,n:2*n]+=dq_v*I; A[0:n]+=dq_u*U
        A[n:2*n,n:2*n]=vv*I; A[n:2*n]+=dv_u*U
        A[2*n:3*n,n:2*n]=I
        if delay>0:
            A[3*n:4*n]=Pa
            for k in range(1,delay): A[3*n+k*n:3*n+(k+1)*n,3*n+(k-1)*n:3*n+k*n]=I
        ev=np.linalg.eigvals(A); eig_list.append(ev)
    return eig_list
def summarize(eigs):
    rad=[];per=[]
    for ev in eigs:
        osc=ev[np.abs(ev.imag)>1e-6]
        i=np.argmax(np.abs(ev)); rad.append(np.abs(ev[i]))
        if len(osc): k=np.argmax(np.abs(osc)); per.append((np.abs(osc[k]), 2*np.pi/np.abs(np.angle(osc[k]))))
        else: per.append((0,np.nan))
    per=np.array(per)
    return dict(rho_med=np.median(rad).round(3), rho_p90=np.percentile(rad,90).round(3), frac_unstable=np.mean(np.array(rad)>1.0).round(2),
                osc_mod_med=np.median(per[:,0]).round(3), osc_period_med=np.nanmedian(per[:,1]).round(1))
Wo=current_weights()
Xtr_turn=Otr[:,:-2][pm['turn']]; Xs=Xtr_turn[rng.choice(len(Xtr_turn),300,replace=False)]
Kq,Kv,Ka=policy_jac(Wo,Xs)
print('train model (kp50,d0):',summarize(closed_loop_eigs(Kq,Kv,Ka,50,14.14,0)))
print('target model (kp25,d2):',summarize(closed_loop_eigs(Kq,Kv,Ka,25,10,2)))
print('kp50,d2:',summarize(closed_loop_eigs(Kq,Kv,Ka,50,14.14,2)))
print('kp25,d0:',summarize(closed_loop_eigs(Kq,Kv,Ka,25,10,0)))
```