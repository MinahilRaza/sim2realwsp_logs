HYPOTHESIS: The target environment delays actions by some number of control steps, so the arm first responds late and the policy's closed loop (reach, grasp and lift) becomes oscillatory or mistimed.

In the target, the first-step displacement is exactly 0 on all joints although the action is large. In training the same action moves the joints about 0.0025 rad per unit of action. The finger opening also lags by a few steps, which points to a pure action delay rather than lower gain. I will estimate the delay by regressing velocity change and displacement on lagged actions a[t-k] for k = 0..8, per joint, and by finding the first step with nonzero motion in each episode. I will also check whether the delay is constant over an episode and across the 20 episodes, and whether the gripper has the same delay.

```python
def first_motion(d,ep,j): 
    dq=np.abs(d['obs'][ep,:,10+j]-d['obs'][ep,0,10+j]); return int(np.argmax(dq>2e-4))
print('first moving step per target episode (joint1):',[first_motion(tg,e,1) for e in range(20)])
print('train:',[first_motion(tr,i,1) for i in idx])
def lagfit(d,eps,j,K=9):
    o=d['obs'][eps];a=d['actions'][eps]
    out=[]
    for k in range(K):
        y=(o[:,K:,10+j]-o[:,K-1:-1,10+j]).ravel()
        x=a[:,K-1-k:a.shape[1]-1-k,j].ravel(); v=o[:,K-1:-1,31+j].ravel()
        X=np.stack([x,v,np.ones(x.size)],1); c,res,_,_=np.linalg.lstsq(X,y,rcond=None)
        out.append(1-res[0]/((y-y.mean())**2).sum())
    return np.array(out)
for j in (0,1,3,5): 
    print('joint',j,'R2 by lag train',np.round(lagfit(tr,idx,j),3)); print('          target',np.round(lagfit(tg,range(20),j),3))
# joint-velocity form: v[t+1] from v[t], a[t-k]
for j in (1,3):
  for nm,d,eps in (('train',tr,idx),('target',tg,range(20))):
    o=d['obs'][eps];a=d['actions'][eps];res=[]
    for k in range(9):
        y=o[:,9:,31+j].ravel(); X=np.stack([a[:,8-k:499-k,j].ravel(),o[:,8:-1,31+j].ravel(),np.ones(y.size)],1)
        c=np.linalg.lstsq(X,y,rcond=None)[0]; res.append(1-((X@c-y)**2).sum()/((y-y.mean())**2).sum())
    print('vel model joint',j,nm,np.round(res,3))
# gripper: which lag explains finger closing/opening motion
gw=lambda d,eps: d['obs'][eps,:,58]-d['obs'][eps,:,59]
for nm,d,eps in (('train',tr,idx),('target',tg,range(20))):
    a=d['actions'][eps];g=gw(d,eps)
    print('gripper corr of dopening[t+1] with a[t-k]',nm,[round(float(np.corrcoef(a[:,8-k:499-k,7].ravel(),g[:,9:].ravel())[0,1]),3) for k in range(9)])
```