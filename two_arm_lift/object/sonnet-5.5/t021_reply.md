HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy's phase-driven descent brings the open fingers to bar height before lateral alignment, so the outer finger lands on top of the raised bar. The lower pot bottom also shrinks the lift margin.

The recorded quat_site always has w ≥ 0 (canonical form), while eef_quat is continuous. So quat_site has to be canonicalised to w ≥ 0, not sign-tracked. The gripper fingers lag the commands in a way my first-order fit misses. robosuite's Panda gripper integrates sign(action) into a finger target (speed per step), and the fingers follow that target with second-order dynamics. I'll model it that way: target c_{t+1} = clip(c_t - s·sign(a), -1, 1), finger p follows a linear second-order response. I'll fit s by a small grid and the linear coefficients by least squares on free-finger steps. This is again a data model of the gripper, not of the policy. Then I'll re-validate the closed-loop surrogate at steps 5-20. Success means median eef error ≲ 2-3 mm at step 15 in both environments.

```python
def fit_gripper(r, speed):
    gs=65 if r==0 else 115; ga=7 if r==0 else 15
    P_=O_tr[:,0:30,gs]; V_=O_tr[:,0:30,gs+2]; Aa=A_tr[:,0:29,ga]
    c=np.zeros((P_.shape[0],30))
    for t in range(29): c[:,t+1]=np.clip(c[:,t]-speed*np.sign(Aa[:,t]),-1,1)   # -1 fully open(?) sign convention fitted
    X=np.stack([P_[:,:-1].ravel(),V_[:,:-1].ravel(),c[:,1:].ravel(),np.ones(Aa.size)],1)
    cp,_,_,_=np.linalg.lstsq(X,P_[:,1:].ravel(),rcond=None); cv,_,_,_=np.linalg.lstsq(X,V_[:,1:].ravel(),rcond=None)
    rp=(P_[:,1:].ravel()-X@cp).std(); rv=(V_[:,1:].ravel()-X@cv).std()
    return cp,cv,rp,rv
for r in (0,1):
    best=None
    for sp in [0.005,0.01,0.02,0.03,0.05,0.1,0.2]:
        cp,cv,rp,rv=fit_gripper(r,sp)
        if best is None or rv<best[3]: best=(cp,cv,rp,rv,sp)
        print('r',r,'speed',sp,'res p',rp.round(5),'res v',rv.round(5))
    GM[r]=best; print('best',best[4],best[0].round(4),best[1].round(4))
```