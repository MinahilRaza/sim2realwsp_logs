HYPOTHESIS: The 2-step action latency destabilizes the policy's stiff posture-holding loops, especially the wrist joints (∂a4/∂q4 ≈ 18, ∂a6/∂q6 ≈ 47 action/rad, plus strong velocity damping). With the half-stiffness servo they are lightly damped at gain 1 and unstable once outputs are scaled up to restore torque. Full torque compensation and training-like damping can't both be had by a uniform gain.

The frontier is clear. At c=1, α=0.5 the target model matches training damping (turn median |λ| 0.79, reach 0.72). Any c≥1.5 is marginal or unstable in the turn phase for every velocity scaling. The position Jacobian is dominated by very stiff joint-angle feedback on joints 4 and 6 (wrist), which is a likely source of delay sensitivity. Next I'll identify which joints carry the dominant fast mode, using eigenvector participation for target c=1 and c=2. If the fast mode lives mainly in the wrist joints (4, 5, 6) while the large joints that push the lever (0–3) are not delay-critical, a joint-selective edit is justified: torque compensation on the big joints and detuning on the wrist. I'll also check whether position-loop or velocity-loop detuning on the critical joints alone restores damping at higher c.

```python
def participation(Kq,Kv,Ka,kp,kd,delay,c=1.0,av=1.0,aa=1.0, pmin=2,pmax=20):
    dq_u,dq_v,dv_u,vv=servo_mats(kp,kd); n=7; nx=3*n+delay*n
    parts=[]
    for i in range(len(Kq)):
        Kq_i=Kq[i,:7]; Kv_i=Kv[i,:7]*av; Ka_i=Ka[i,:7]*aa
        Pa=np.zeros((n,nx)); Pa[:,0:n]=Kq_i; Pa[:,n:2*n]=Kv_i+Ka_i*KAPPA; Pa[:,2*n:3*n]=-Ka_i*KAPPA; Pa*=c
        A=np.zeros((nx,nx)); I=np.eye(n)
        U=np.zeros((n,nx)); U[:,3*n+(delay-1)*n:3*n+delay*n]=I
        A[0:n,0:n]=I; A[0:n,n:2*n]+=dq_v*I; A[0:n]+=dq_u*U; A[n:2*n,n:2*n]=vv*I; A[n:2*n]+=dv_u*U; A[2*n:3*n,n:2*n]=I
        A[3*n:4*n]=Pa
        for k in range(1,delay): A[3*n+k*n:3*n+(k+1)*n,3*n+(k-1)*n:3*n+k*n]=I
        ev,V=np.linalg.eig(A); ang=np.abs(np.angle(ev)); per=np.where(ang>1e-9,2*np.pi/np.maximum(ang,1e-9),np.inf)
        m=np.where((per>=pmin)&(per<=pmax))[0]
        k=m[np.argmax(np.abs(ev[m]))]; v=V[:,k]
        # participation by joint: use velocity components
        p=np.abs(v[n:2*n])**2; parts.append(p/p.sum())
    return np.mean(parts,0).round(3)
print('target c=1 participation (vel comps by joint):',participation(Kq,Kv,Ka,25,10,2,1.0))
print('target c=2 participation:',participation(Kq,Kv,Ka,25,10,2,2.0))
print('target c=2 a=.5 participation:',participation(Kq,Kv,Ka,25,10,2,2.0,0.5,0.5))
print('reach target c=1:',participation(Kq_r,Kv_r,Ka_r,25,10,2,1.0))
# diagonal loop gains per joint (raw): Kq_jj, Kv_jj+KAPPA*Ka_jj
print('Kq diag med',np.median(np.einsum('nii->ni',Kq[:,:7,:7]),0).round(2))
print('Kv diag med',np.median(np.einsum('nii->ni',Kv[:,:7,:7]),0).round(2), ' Ka*K diag', (KAPPA*np.median(np.einsum('nii->ni',Ka[:,:7,:7]),0)).round(2))
# single-joint (decoupled) fast modulus with each joint's own diag gains, target c=1 and c=2
def single_joint_mod(kq,kv,ka,kp,kd,delay,c):
    dq_u,dq_v,dv_u,vv=servo_mats(kp,kd); nx=3+delay
    A=np.zeros((nx,nx)); P=np.array([kq,kv+KAPPA*ka,-KAPPA*ka]+[0]*delay)*c
    U=np.zeros(nx); 
    if delay==0: U=P
    else: U[2+delay]=1
    A[0,0]=1; A[0,1]+=dq_v; A[0]+=dq_u*U; A[1,1]=vv; A[1]+=dv_u*U; A[2,1]=1
    if delay>0:
        A[3]=P
        for k in range(1,delay): A[3+k,3+k-1]=1
    return np.abs(np.linalg.eigvals(A)).max()
dg_q=np.median(np.einsum('nii->ni',Kq[:,:7,:7]),0); dg_v=np.median(np.einsum('nii->ni',Kv[:,:7,:7]),0); dg_a=np.median(np.einsum('nii->ni',Ka[:,:7,:7]),0)
for j in range(7):
    print(j,'train',round(single_joint_mod(dg_q[j],dg_v[j],dg_a[j],50,14.14,0,1),3),'target c1',round(single_joint_mod(dg_q[j],dg_v[j],dg_a[j],25,10,2,1),3),'c2',round(single_joint_mod(dg_q[j],dg_v[j],dg_a[j],25,10,2,2),3))
```