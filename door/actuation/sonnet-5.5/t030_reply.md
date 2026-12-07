HYPOTHESIS: the target's 2-step delay turns the policy's learned negative velocity feedback into a ringing loop (spectral radius 0.78 against 0.42 in training, rising to 0.95 if the output gain were simply doubled), and the arm's push is about half as strong; both reduce the margin on the less favourable door rotations, which is why all 6 target episodes with rotation < 0.9 fail (0 of 6, against 90% in training).

The rotation split is sharp: target success is 0% for rotation < 0.9, 40% for 0.9-0.95 and 100% above 0.95, while in training the same low-rotation episodes mostly succeed. The damping-loop analysis shows that the delay raises the spectral radius of the velocity-feedback loop from 0.42 to 0.78 (kp 25) or 0.82 (kp 32), and pure output scaling by 2 would push it to about 0.95-1.0. So output gain alone is unsafe, and the damping path (reading velocity) is the element that has to change. I'll compare two ways to fix that path, with exact loop numbers: (a) scale the velocity reading down, or (b) read a lead-compensated velocity v + τ·acc, if joint_acc is a finite difference of velocity, which I'll verify on the data first.

```python
# (a) verify acc definition: acc_t ?= (v_t - v_{t-1})/dt  or (v_{t+1}-v_t)/dt
v_=Oall[:,:,35:42]; a_=Oall[:,:,42:49]
bk=(v_[:,1:]-v_[:,:-1])/0.05     # (v_t - v_{t-1})/dt, aligned to t=1..
fw=bk                              # forward diff for t=0..: (v_{t+1}-v_t)/dt
for nm,(x,y) in {'acc_t vs (v_t-v_{t-1})/dt':(a_[:,1:],bk),'acc_t vs (v_{t+1}-v_t)/dt':(a_[:,:-1],fw)}.items():
    x=x.reshape(-1,7); y=y.reshape(-1,7)
    print(nm,'corr per joint',[np.corrcoef(x[:,j],y[:,j])[0,1].round(3) for j in range(7)],' slope',[ (x[:,j]*y[:,j]).sum()/(y[:,j]**2).sum() for j in range(7)][:3])
# (b) loop analysis with lead term on velocity: a_t = -D (v_t + tau*acc_t), acc_t=(v_t-v_{t-1})/dt
def spec_radius2(Dm,kp,delay,scale=1.0,tau=0.0,dt=0.05):
    al,be=arm_ab(kp); n=7; L=delay+1
    # state vector: [v_t, v_{t-1}, a_{t-1},...,a_{t-delay}]  (a_{t-k} history for delay)
    nh=delay
    N=n*2+n*nh
    M=np.zeros((N,N))
    # a_t = -scale*D (v_t + tau/dt (v_t - v_{t-1}))
    c0=(1+tau/dt); c1=-tau/dt
    Ca_v=-scale*Dm*c0; Ca_vm=-scale*Dm*c1     # a_t = Ca_v v_t + Ca_vm v_{t-1}
    # u_t = a_{t-delay} = (if delay==0) a_t else history[delay-1]
    # new v_{t+1}
    M[0:n,0:n]=al*np.eye(n)
    if delay==0:
        M[0:n,0:n]+=be*Ca_v; M[0:n,n:2*n]+=be*Ca_vm
    else:
        M[0:n,2*n+n*(delay-1):2*n+n*delay]+=be*np.eye(n)
    M[n:2*n,0:n]=np.eye(n)   # v_{t}
    if delay>=1:
        M[2*n:3*n,0:n]=Ca_v; M[2*n:3*n,n:2*n]=Ca_vm   # a_t
        for k in range(1,delay): M[2*n+n*k:2*n+n*(k+1), 2*n+n*(k-1):2*n+n*k]=np.eye(n)
    return np.abs(np.linalg.eigvals(M)).max()
print('train ref (kp50,d0,g=1,tau=0):', round(spec_radius2(Dm,50,0),3))
for kp in [25,32]:
    print(f'--- target kp={kp}, delay 2')
    for g in [1.0,1.5,2.0]:
        row=[(tau,round(spec_radius2(Dm,kp,2,g,tau),3)) for tau in [0.0,0.05,0.1,0.15,0.2]]
        print(' g',g,'lead tau (s) -> rho:',row)
    print(' velocity-scale s_v (g=1.5):',[(s,round(spec_radius2(Dm,kp,2,1.5*s),3)) for s in [1.0,0.7,0.5,0.35,0.25,0.0]])
```