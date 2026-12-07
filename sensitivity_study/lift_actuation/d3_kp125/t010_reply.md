HYPOTHESIS: A 3-step (150 ms) action delay plus a 1.22 times stronger arm response destabilise the policy's feedback loop (a limit cycle at about 1.3 Hz). The same delay makes the gripper command flip at the wrong times, so grasps and lifts fail.

The kinematics are nearly linear: a constant Jacobian explains 97 to 99% of the eef motion, and the Jacobians from training and target agree, so a fixed linear predictor from joint velocity to future eef position is a good approximation. gripper_to_cube_pos equals cube_pos - eef_pos to 1e-7, so its predicted shift is -J dq. Now I will compute the policy's local gain matrix K (action change per radian of joint position and per rad/s of joint velocity) by finite differences with consistent observations, at real recorded states. Then I will build the linear closed loop of arm plant, delay and K, with the fitted coefficients for training (delay 0) and target (delay 3). The spectral radius should be below 1 in training and above 1 in the target if the delay destabilises the loop; if it stays below 1 in the target, the limit cycle must come from something else and I will look elsewhere.

```python
J=k['eef_pos'][0].T; Jq=k['eef_quat'][0].T; Jqs=k['eef_quat_site'][0].T
# acc model: which lag of a explains joint_acc
for j in (0,1,3):
    for nm,d,eps,kk in (('train',tr,idx,0),('target',tg,list(range(20)),3)):
        o=d['obs'][eps];a=d['actions'][eps];T=o.shape[1]
        X=np.stack([a[:,:T-1-kk,j].ravel(),o[:,kk:-1,31+j].ravel(),o[:,kk+1:,31+j].ravel()],1);y=o[:,kk+1:,38+j].ravel()
        c=np.linalg.lstsq(X,y,rcond=None)[0]; print('joint',j,nm,'acc[t+1] ~ [a_applied, v_t, v_t+1]',np.round(c,3),'R2',round(1-((X@c-y)**2).sum()/((y-y.mean())**2).sum(),3))
def perturb(ob,j,dq=0.0,dv=0.0):
    x=ob.copy(); c=10+j
    if dq:
        x[:,c]+=dq; x[:,17+j]=np.cos(x[:,c]); x[:,24+j]=np.sin(x[:,c])
        x[:,45:48]+=J[:,j]*dq; x[:,7:10]-=J[:,j]*dq
        x[:,48:52]+=Jq[:,j]*dq; x[:,52:56]+=Jqs[:,j]*dq
    if dv: x[:,31+j]+=dv
    return x
def gainK(W,ob,eps_q=1e-2,eps_v=5e-2):
    n=ob.shape[0]; Kq=np.zeros((n,8,7));Kv=np.zeros((n,8,7))
    for j in range(7):
        Kq[:,:,j]=(policy_act(W,perturb(ob,j,dq=eps_q))-policy_act(W,perturb(ob,j,dq=-eps_q)))/(2*eps_q)
        Kv[:,:,j]=(policy_act(W,perturb(ob,j,dv=eps_v))-policy_act(W,perturb(ob,j,dv=-eps_v)))/(2*eps_v)
    return Kq,Kv
cq=ctr[:,0];  # per joint train coefficients dq/da
A_tr=ctr; A_tg=ctg
def closed(Kq,Kv,C,delay):
    # state: [q(7),v(7), a hist (delay*7)], C rows [dq/da, dv/da, dq/dv, dv/dv]; a uses first 7 outputs
    n=14+7*delay; M=np.zeros((n,n))
    Ka=np.concatenate([Kq[:7],Kv[:7]],1)
    def add(A,ii,jj,B): A[ii:ii+B.shape[0],jj:jj+B.shape[1]]+=B
    # q' = q + c1*a_d + c3*v ; v' = c4 v + c2 a_d
    add(M,0,0,np.eye(7)); add(M,0,7,np.diag(C[:,2])); add(M,7,7,np.diag(C[:,3]))
    if delay==0:
        add(M,0,0,np.diag(C[:,0])@Ka[:,:7]); add(M,0,7,np.diag(C[:,0])@Ka[:,7:]); add(M,7,0,np.diag(C[:,1])@Ka[:,:7]); add(M,7,7,np.diag(C[:,1])@Ka[:,7:])
    else:
        add(M,0,14+7*(delay-1),np.diag(C[:,0])); add(M,7,14+7*(delay-1),np.diag(C[:,1]))
        add(M,14,0,Ka[:,:7]); add(M,14,7,Ka[:,7:])
        for i in range(delay-1): add(M,14+7*(i+1),14+7*i,np.eye(7))
    return M
def specs(W,ob,C,delay):
    Kq,Kv=gainK(W,ob); r=[]
    for i in range(len(ob)): r.append(np.abs(np.linalg.eigvals(closed(Kq[i],Kv[i],C,delay))).max())
    return np.array(r),Kq,Kv
sets={'approach':tr['obs'][idx][:,30:80:5].reshape(-1,60),'hold':tr['obs'][idx][:,150:400:25].reshape(-1,60),'tg approach':tg['obs'][:,30:80:5].reshape(-1,60)}
for nm,ob in sets.items():
    r0,Kq,Kv=specs(P,ob,ctr,0); r3,_,_=specs(P,ob,ctg,3); r0g,_,_=specs(P,ob,ctg,0); r3t,_,_=specs(P,ob,ctr,3)
    print(nm,'max|eig| medians: train plant d0',np.round(np.median(r0),3),'target plant d3',np.round(np.median(r3),3),'target gains d0',np.round(np.median(r0g),3),'train gains d3',np.round(np.median(r3t),3),'| frac>1: d0',np.mean(r0>1).round(2),'d3',np.mean(r3>1).round(2))
    print('  mean |Kq| row norms',np.round(np.linalg.norm(Kq,axis=2).mean(0),1),'mean |Kv|',np.round(np.linalg.norm(Kv,axis=2).mean(0),2))
```