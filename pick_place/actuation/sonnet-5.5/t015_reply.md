HYPOTHESIS: the policy misreads the dynamic input channels in the target (joint_vel, joint_acc, gripper_qvel). Their values for a given task state are not what the policy learned to expect, because the arm is softer and slower and commands take effect 2 steps late.

The swap test is decisive. Replacing only the dynamic channels with their matched training values removes almost all of the action discrepancy: arm 0.326 to 0.055, a7 0.467 to 0.038, a7 sign disagreement 23% to 1.5%. Positions barely matter. So the repair has to make the network read these channels as in training. To do this from physics and not from fitting weights, I will identify what joint_acc and joint_vel actually are in each environment. That means checking whether acc equals the finite difference of v, or the instantaneous controller acceleration kp(e - dq) - kd·v, and finding the target kp and kd from the step response. Then I can derive the exact conversion of the channels.

```python
import numpy as np
dt=0.05
def acc_relation(O, A, k, name, t0=8, T1=450):
    v=O[:,:,sl['joint_vel']]; ac=O[:,:,sl['joint_acc']]; q=O[:,:,sl['joint_pos']]
    t=np.arange(t0,T1)
    res=[]
    for j in range(7):
        y=ac[:,t,j].ravel()
        # candidates: finite diff of obs vel: (v[t+1]-v[t])/dt, (v[t]-v[t-1])/dt ; and controller-form kp*(e - dq_next) - kd*v
        fd_next=((v[:,t+1,j]-v[:,t,j])/dt).ravel(); fd_prev=((v[:,t,j]-v[:,t-1,j])/dt).ravel()
        res.append((np.corrcoef(y,fd_next)[0,1],np.corrcoef(y,fd_prev)[0,1]))
    res=np.array(res)
    print(name,'corr(acc_t, (v_{t+1}-v_t)/dt) per joint',np.round(res[:,0],2),' corr(acc_t,(v_t-v_{t-1})/dt)',np.round(res[:,1],2))
    # linear regression: acc_t ~ v_t, v_{t+1}, u_t (u=0.05*a_{t-k}), dq_t
    out=[]
    for j in range(7):
        X=np.stack([v[:,t,j].ravel(), v[:,t+1,j].ravel(), (0.05*A[:,t-k,j]).ravel()],1)
        y=ac[:,t,j].ravel()
        c,*_=np.linalg.lstsq(X,y,rcond=None); r2=1-((y-X@c)**2).sum()/((y-y.mean())**2).sum()
        out.append(list(c)+[r2])
    out=np.array(out); print(name,' acc_t ~ [v_t, v_{t+1}, u]  mean coefs',np.round(out[:,:3].mean(0),2),' R2',np.round(out[:,3].mean(),3))
acc_relation(O_trall,A_trall,0,'train ')
acc_relation(O_tg,A_tg,2,'target')
# train/target magnitude of acc in steps where the commanded action is steady
for nm,O,A,k in [('train',O_trall,A_trall,0),('target',O_tg,A_tg,2)]:
    ac=O[:,10:300,sl['joint_acc']]; v=O[:,10:300,sl['joint_vel']]
    print(nm,'std acc per joint',np.round(ac.std((0,1)),3),' std vel',np.round(v.std((0,1)),3))
```