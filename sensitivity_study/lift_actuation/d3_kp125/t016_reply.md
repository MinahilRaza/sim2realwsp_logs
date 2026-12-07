HYPOTHESIS: A 3-step (150 ms) action delay plus a 1.22 times stronger arm response destabilise the policy's feedback loop. In the hold phase the joint velocity and acceleration inputs drag a7 down. The arm gain is the loop's core problem, and the velocity/acceleration inputs must be included in the stability analysis.

The low-pass test says a7's fast variation while lifted comes from joint velocity (0.28 mean change, sign flips 18%) and joint acceleration (0.13 to 0.33), not from gripper_qpos, gripper_qvel or gtc. The arm's oscillation leaks into the gripper command, so reducing the arm gains should also steady a7. My linear closed-loop model ignored joint_acc, which contains the last applied torque (a direct feedthrough). I will now add it, with the fitted acc model (R2 0.87-1.0), and then evaluate a few physically chosen arm-row scales (s = 1, 1/1.22, 0.6, 0.45, 0.3) on hold, approach and target-state sets, for both the target plant (d = 3) and the training plant (d = 0). The check is that the radius is below 1 for the target while still at or below its original value for the training plant.

```python
def accfit(d,eps,kk):
    cs=[]
    for j in range(7):
        o=d['obs'][eps];a=d['actions'][eps];T=o.shape[1]
        X=np.stack([a[:,:T-1-kk,j].ravel(),o[:,kk:-1,31+j].ravel(),o[:,kk+1:,31+j].ravel()],1);y=o[:,kk+1:,38+j].ravel()
        cs.append(np.linalg.lstsq(X,y,rcond=None)[0])
    return np.array(cs)
acc_tr=accfit(tr,idx,0); acc_tg=accfit(tg,list(range(20)),3)
print('acc coeffs [a_app, v_prev, v_now] train',np.round(acc_tr.mean(0),2),'target',np.round(acc_tg.mean(0),2))
def perturb3(ob,j,dq=0.0,dv=0.0,dac=0.0):
    x=perturb(ob,j,dq,dv)
    if dac: x[:,38+j]+=dac
    return x
def gainK3(W,ob,eps_q=1e-2,eps_v=5e-2,eps_a=1.0,raw=False):
    n=ob.shape[0];Kq=np.zeros((n,7,7));Kv=Kq.copy();Ka=Kq.copy()
    f=(lambda X: policy_act(W,X)) if not raw else (lambda X: np.array(policy_forward(W,X)[5]))
    for j in range(7):
        Kq[:,:,j]=((f(perturb3(ob,j,dq=eps_q))-f(perturb3(ob,j,dq=-eps_q)))[:,:7])/(2*eps_q)
        Kv[:,:,j]=((f(perturb3(ob,j,dv=eps_v))-f(perturb3(ob,j,dv=-eps_v)))[:,:7])/(2*eps_v)
        Ka[:,:,j]=((f(perturb3(ob,j,dac=eps_a))-f(perturb3(ob,j,dac=-eps_a)))[:,:7])/(2*eps_a)
    return Kq,Kv,Ka
def closed3(Kq,Kv,Ka,C,AC,delay):
    # state order: q(7), v(7), v_prev(7), a_hist (delay slots): a_{t-1..t-delay}; delay>=1 else none
    n=21+7*(delay)
    # policy input at t: q_t, v_t, acc_t = AC0*a_{t-1-delay}... need a_{t-1-delay}: for delay>=1 use stored oldest slot of size delay+1
    N=21+7*(delay+1); M=np.zeros((N,N)); I=np.eye(7)
    def put(r,c,B): M[r:r+7,c:c+7]+=B
    hist=lambda i:21+7*i  # i=0 newest a_{t-1}, ... i=delay oldest a_{t-1-delay}
    # plant: q_{t+1}=q_t + C0 a_{t-delay} + C2 v_t ; v_{t+1}=C3 v_t + C1 a_{t-delay}; a_{t-delay}: if delay==0 it is a_t itself
    def a_expr(): # returns list of (matrix col offset)
        pass
    # u_t = Kq q_t + Kv v_t + Ka acc_t ; acc_t = AC0 a_{t-1-delay} + AC1 v_{t-1} + AC2 v_t
    U=np.zeros((7,N)); U[:,0:7]=Kq; U[:,7:14]=Kv+Ka@np.diag(AC[:,2]); U[:,14:21]=Ka@np.diag(AC[:,1]); U[:,hist(delay):hist(delay)+7]+=Ka@np.diag(AC[:,0])
    # applied action at step t: delay==0 -> u_t ; else stored a_{t-delay} = hist(delay-1)
    put(0,0,I); put(0,7,np.diag(C[:,2])); put(7,7,np.diag(C[:,3])); put(14,7,I)
    if delay==0: M[0:7,:]+=np.diag(C[:,0])@U; M[7:14,:]+=np.diag(C[:,1])@U
    else:
        M[0:7,hist(delay-1):hist(delay-1)+7]+=np.diag(C[:,0]); M[7:14,hist(delay-1):hist(delay-1)+7]+=np.diag(C[:,1])
    # history shift: new a_{t} stored in hist(0) next step
    M[hist(0):hist(0)+7,:]+=U
    for i in range(delay): M[hist(i+1):hist(i+1)+7,hist(i):hist(i)+7]+=I
    return M
def specs3(W,ob,C,AC,delay):
    Kq,Kv,Ka=gainK3(W,ob); r=[]
    for i in range(len(ob)): 
        Ac=AC
        r.append(np.abs(np.linalg.eigvals(closed3(Kq[i],Kv[i],Ka[i],C,Ac,delay))).max())
    return np.array(r)
for s in (1.0,1/1.22,0.6,0.45,0.3):
    W=editFV(0,1,s)
    print('s',round(s,2),'hold d3',round(float(np.median(specs3(W,obH,ctg,acc_tg,3))),3),'app d3',round(float(np.median(specs3(W,obA,ctg,acc_tg,3))),3),'tgstates d3',round(float(np.median(specs3(W,sets['tg approach'][:40],ctg,acc_tg,3))),3),'|| train d0 hold',round(float(np.median(specs3(W,obH,ctr,acc_tr,0))),3),'app',round(float(np.median(specs3(W,obA,ctr,acc_tr,0))),3))
```

I'll compare s.