HYPOTHESIS: the target applies the policy's arm and gripper commands about 2 control steps late and with a weaker effective response (lag-2 weight about 0.53, lag-3 about 0.1, sum about 0.69). The cause could be a lower controller stiffness, an action scale, or both.

A softer controller would also explain the weaker lag-2 response, because from rest the first-step displacement scales roughly with ω². Halving kp gives about 0.54×, which matches. I'll test this with an explicit plant model: a critically damped joint tracking q+0.05·A. I'll validate it on training with one-step-ahead prediction (known kp=50), then fit delay, gain and ω on the target to compare the two explanations.

```python
qd_tr=O_tr[:,:,31:38]; qd_tg=O_tg[:,:,31:38]
def step_pred(q,qd,A,omega,T=0.05):
    x0=-0.05*A; x=(x0+(qd+omega*x0)*T)*np.exp(-omega*T)
    return q+0.05*A+x   # q[t+1]
def eval_model(Q,QD,Act,omega,scale,delay,t0=8):
    # one-step-ahead: A[t]=scale*a[t-delay]
    ts=np.arange(t0,Q.shape[1]-1)
    A=scale*Act[:,ts-delay,:7]
    pred=step_pred(Q[:,ts],QD[:,ts],A,omega)
    err=(pred-Q[:,ts+1])
    dqa=Q[:,ts+1]-Q[:,ts]
    return 1-(err**2).sum()/((dqa-dqa.mean())**2).sum(), np.sqrt((err**2).mean())
Qtr=O_tr[:,:,10:17]; Qtg=O_tg[:,:,10:17]
print("train, kp50 delay0:",eval_model(Qtr,qd_tr,A_tr,np.sqrt(50),1.0,0))
# check joint_vel units: compare qd obs vs dq/0.05
print("qd vs dq/0.05 corr", np.corrcoef(qd_tr[:,10:-1].ravel(), ((Qtr[:,1:]-Qtr[:,:-1])/0.05)[:,10:].ravel())[0,1])
print("target, kp50 delay 2 scale1:",eval_model(Qtg,qd_tg,A_tg,np.sqrt(50),1.0,2))
print("grid (omega, scale, delay) -> R2, rmse (target)")
res=[]
for d in (1,2,3):
    for kp in (12.5,25,35,50):
        for s in (0.5,0.75,1.0):
            r2,rm=eval_model(Qtg,qd_tg,A_tg,np.sqrt(kp),s,d); res.append((d,kp,s,r2,rm))
res.sort(key=lambda r:-r[3])
for r in res[:10]: print(r)
```