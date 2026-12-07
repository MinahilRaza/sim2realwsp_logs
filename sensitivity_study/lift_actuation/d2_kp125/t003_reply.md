HYPOTHESIS: the target environment delays actions by a small number of control steps (the arm does not move at all in the first step and the gripper starts late), so the policy acts on stale consequences; other differences may also exist.

At step 1 the target arm velocity and acceleration are exactly zero on all joints even though the same action was sent, and the gripper also lags. That is a transport delay, not a weak actuator. Now I will measure the delay exactly. In the training data I fit a per-joint one-step response (velocity change from the current action and state), then in the target data I check which lag of the action explains the response. I will also check whether the residual response matches training once the lag is accounted for, i.e. whether gain, damping, friction or gravity differ as well.

```python
for t in range(1,8):
    print('t',t,'target vel',T[:,t,31:38].mean(0),'train vel',O[:,t,31:38].mean(0))
    print('    target acc',T[:,t,38:45].mean(0),'train acc',O[:,t,38:45].mean(0))
for t in range(0,8): print('t',t,'gq train',O[:,t,56].mean(),'tgt',T[:,t,56].mean(),'gv train',O[:,t,58].mean(),'tgt',T[:,t,58].mean())
# one-step response regression on data (model of the DATA only)
def feats(obs,act,lag,t0,t1):
    X=[];Y=[]
    q=obs[:,:,10:17]; v=obs[:,:,31:38]
    E=obs.shape[0]
    for t in range(max(t0,lag),t1):
        X.append(np.concatenate([act[:,t-lag,:7],v[:,t],np.ones((E,1))],1)); Y.append(v[:,t+1])
    return np.concatenate(X),np.concatenate(Y)
for nm,ob,ac in [('train',tr['obs'],tr['actions']),('target',T,At)]:
    for lag in range(0,6):
        X,Y=feats(ob,ac,lag,5,60)
        B,res,_,_=np.linalg.lstsq(X,Y,rcond=None)
        r2=1-((Y-X@B)**2).sum(0)/((Y-Y.mean(0))**2).sum(0)
        print(nm,'lag',lag,'R2',r2)
```