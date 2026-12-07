HYPOTHESIS: the target environment applies the commanded joint targets with a delay (the first action produces no motion at all in step 1), i.e. an action latency, which de-synchronises the policy's timed sequence (reach/close/lift) and causes grasp failures.

In the target, the same first action produces exactly zero joint displacement and zero velocity at step 1, and the regression dq ≈ c1·(0.05a) + c2·v gives c1 ≈ 0.005 in target vs ≈ 0.05 in training, which is what a delayed (not weakened) response looks like: the current action barely explains the next displacement. I will now test the latency hypothesis directly: cross-correlate joint displacement with the action lagged by k steps in each environment, and compare the target's early velocity trace with the training trace shifted by k. If the target dq is best explained by a_{t-k} with k ≥ 1 (and the fit coefficient recovers ≈0.05), the delay hypothesis is confirmed and k gives its size.

```python
def lagfit(o,a,k):
    q=o[:,:-1,jp]; qn=o[:,1:,jp]; v=o[:,:-1,jv]
    T=q.shape[1]
    act=np.zeros_like(a[:,:-1,:7]); 
    if k>0: act[:,k:]=a[:,:T-k,:7]
    else: act=a[:,:T,:7]
    act=act*0.05
    dq=(qn-q)[:,k:].reshape(-1,7); X=np.stack([act[:,k:].reshape(-1,7), v[:,k:].reshape(-1,7)],-1)
    coefs=[];r2=[]
    for j in range(7):
        A=X[:,j,:]; coef,res,_,_=np.linalg.lstsq(A,dq[:,j],rcond=None); coefs.append(coef[0])
        pred=A@coef; r2.append(1-((dq[:,j]-pred)**2).sum()/((dq[:,j]-dq[:,j].mean())**2).sum())
    return np.round(coefs,3), np.round(r2,3)
for k in range(0,5):
    print('train lag',k, lagfit(tr['obs'],tr['actions'],k))
for k in range(0,5):
    print('target lag',k, lagfit(tg['obs'],tg['actions'],k))
# early velocity trace of episode 0 joint 0
print('train vel j0 steps0-8', np.round(otr[0,:9,jv][:,0],3))
print('target vel j0 steps0-8', np.round(otg[0,:9,jv][:,0],3))
print('train a0 steps0-8', np.round(atr[0,:9,0],2)); print('target a0 steps0-8', np.round(atg[0,:9,0],2))
```