HYPOTHESIS: The target's 2-step action latency makes the policy's high-gain joint velocity/acceleration feedback lightly damped. The ~8–9-step oscillation in the arm and gripper commands has 3–5× the training band power. Combined with the half-stiffness servo (half the torque per output), this prevents a clean turn-and-unlatch. A fix needs both torque compensation and a fast loop that stays stable under the delay.

Period-6–12 action power is 3–5× higher in every target episode than in training (arm 0.11–0.25 vs 0.03–0.07, gripper 0.42–0.71 vs 0.11–0.19). Failures don't show more oscillation than successes, because they become static at the stall. So the oscillation is a general symptom of the delay rather than the sole failure trigger, and torque/posture also matter. The gripper normally starts closing around handle angle 0.9–1.1, just before the latch releases; in target failures it never gets below 0.04. Next I'll extend the linear closed-loop model with separate edit factors: arm output gain c (torque compensation), velocity-input scale α_v and acc-input scale α_a (fast-loop gain), and position anticipation τ (the network reads q+τ·v). I'll tabulate fast-mode modulus for a small set of physically motivated combinations. The question: can c≈2 (full torque) coexist with training-like damping (|λ|≈0.8) if α_v/α_a are reduced, or is anticipation needed?

```python
def closed_loop_eigs2(Kq,Kv,Ka,kp,kd,delay,c=1.0,av=1.0,aa=1.0,tau=0.0,beta=0.0):
    """c: output gain; av,aa: input scale on vel/acc; tau: network reads q+tau*v (s); beta: network reads v+beta*acc"""
    dq_u,dq_v,dv_u,vv=servo_mats(kp,kd)
    n=7; nx=3*n+delay*n; out=[]
    for i in range(len(Kq)):
        Kq_i=Kq[i,:7]; Kv_i=Kv[i,:7]*av; Ka_i=Ka[i,:7]*aa
        # network inputs: q_in=q+tau*v ; v_in = av*(v+beta*acc) ; acc_in = aa*acc ; acc = KAPPA (v-vp)
        Pq=Kq_i; Pv=Kq_i*tau + Kv_i + Kv_i*beta*KAPPA + Ka_i*KAPPA; Pvp= -Kv_i*beta*KAPPA - Ka_i*KAPPA
        Pa=np.zeros((n,nx)); Pa[:,0:n]=Pq; Pa[:,n:2*n]=Pv; Pa[:,2*n:3*n]=Pvp; Pa*=c
        A=np.zeros((nx,nx)); I=np.eye(n)
        if delay==0: U=Pa
        else: U=np.zeros((n,nx)); U[:,3*n+(delay-1)*n:3*n+delay*n]=I
        A[0:n,0:n]=I; A[0:n,n:2*n]+=dq_v*I; A[0:n]+=dq_u*U
        A[n:2*n,n:2*n]=vv*I; A[n:2*n]+=dv_u*U
        A[2*n:3*n,n:2*n]=I
        if delay>0:
            A[3*n:4*n]=Pa
            for k in range(1,delay): A[3*n+k*n:3*n+(k+1)*n,3*n+(k-1)*n:3*n+k*n]=I
        out.append(np.linalg.eigvals(A))
    return out
rows=[]
for (c,av,aa,tau,beta) in [(1,1,1,0,0),(2,1,1,0,0),(2,0.5,0.5,0,0),(2,0.35,0.35,0,0),(2,0.5,0,0,0),(2,0.25,0.25,0,0),(2,0.5,0.5,0.1,0),(2,0.35,0.35,0.1,0),(1.5,0.5,0.5,0,0),(1,0.5,0.5,0,0),(1,1,0,0,0),(1,0.5,0,0,0),(2,1,1,0,0.05),(2,0.5,0.5,0,0.05)]:
    s=summarize2(closed_loop_eigs2(Kq,Kv,Ka,25,10,2,c,av,aa,tau,beta)); s2=summarize2(closed_loop_eigs2(Kq_r,Kv_r,Ka_r,25,10,2,c,av,aa,tau,beta))
    rows.append(dict(c=c,av=av,aa=aa,tau=tau,beta=beta,turn_fast=s['fast_med'],turn_p90=s['fast_p90'],turn_per=s['period_med'],turn_unst=s['frac_fast_unst'],
                     reach_fast=s2['fast_med'],reach_p90=s2['fast_p90'],reach_unst=s2['frac_fast_unst'],slow_unst=s['frac_slow_unst']))
print(pd.DataFrame(rows).to_string())
```