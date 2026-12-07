HYPOTHESIS: the target environment delays the joint commands by about 2 control steps (100 ms) and/or filters them, so the arm lags the policy's intent, which de-synchronises the timed grasp (gripper closes before the hand has arrived) and causes failures.

The target velocity is exactly zero for two steps after the first command and then ramps up more slowly (−0.048 vs −0.088 rad/s after the first effective step); the displacement is best explained by the action 2 steps earlier (R² 0.99 at lag 2) but with coefficient 0.026 instead of 0.05, which suggests a delay plus smoothing (or lower stiffness). I will now look at a longer stretch where a0 is saturated at −1 in both environments to compare the steady-state velocity (same steady velocity = pure delay/filter; lower = weaker gain), and fit a first-order filter + delay model of the target per joint. I also need to check the gripper response (finger closing speed/timing), since the grasp is the failing phase. This determines whether the fix should make the policy anticipate (act earlier/longer) or act more strongly.

```python
# steady-state velocity comparison during saturated a0=-1 stretches
for e in [0,2,8]:
    print('ep',e,'train a0 first 40', ''.join('-' if a<-0.99 else '.' for a in atr[e,:40,0]))
    print('      targ a0 first 40', ''.join('-' if a<-0.99 else '.' for a in atg[e,:40,0]))
    print(' train v0', np.round(otr[e,:40:3,jv][:,0],3))
    print(' targ  v0', np.round(otg[e,:40:3,jv][:,0],3))
# fit a model: q_{t+1} - q_t = c*v_t + sum_k g_k * 0.05*a_{t-k}, k=0..5 to get impulse response per env (joint 0, all joints pooled)
def impulse(o,a,K=6):
    q=o[:,:-1,jp]; qn=o[:,1:,jp]; v=o[:,:-1,jv]; T=q.shape[1]
    feats=[v[:,K:].reshape(-1,7)]
    for k in range(K): feats.append(0.05*a[:,K-k:T-k,:7].reshape(-1,7))
    dq=(qn-q)[:,K:].reshape(-1,7)
    X=np.stack(feats,-1)  # N,7,K+1
    out=[]
    for j in range(7):
        coef,_,_,_=np.linalg.lstsq(X[:,j,:],dq[:,j],rcond=None); out.append(coef)
    return np.round(np.array(out),3)
print('train [v, a_t, a_t-1, ..., a_t-5]'); print(impulse(tr['obs'],tr['actions']))
print('target'); print(impulse(tg['obs'],tg['actions']))
```