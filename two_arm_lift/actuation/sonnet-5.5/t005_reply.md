HYPOTHESIS: The policy oscillates in the target environment. Robot1's actions swing widely (std 0.4–0.8 per joint, mean near 0) instead of holding steady, which suggests the target arms respond differently to the same commands (e.g. a different controller gain, damping or action scale), so the learned feedback overshoots or fails to converge.

In target episode 9, robot1's actions have large standard deviations (0.37–0.83) and near-zero means, while its joints barely move. In training, robot1's steady-state actions are consistent: joint 3 ≈ +0.99, joint 4 ≈ +1.0, gripper +0.35. So the policy is dithering, not commanding a consistent approach. To test whether the arm dynamics changed, I'll fit a per-joint linear model v_{t+1} = α·v_t + β·a_t. I'll fit it on the contact-free first 15 steps of every episode in both environments and compare α and β. A clearly different β (action → velocity gain) or α (damping) in the target would confirm an actuation change. If they match, I'll turn to object-side causes such as pot mass or friction. I'll also compare action roughness (mean |Δa|) between environments.

```python
def fit_dyn(d, t0, t1):
    o=d['obs']; a=d['actions']
    res=[]
    for j in range(14):
        idx = 40+j if j<7 else 90+(j-7)
        ai = j if j<7 else 8+(j-7)
        v=o[:,t0:t1,idx]; vn=o[:,t0+1:t1+1,idx]; aa=a[:,t0:t1,ai]
        X=np.stack([v.ravel(),aa.ravel()],1); y=vn.ravel()
        c,_,_,_=np.linalg.lstsq(X,y,rcond=None)
        r2=1-np.sum((y-X@c)**2)/np.sum((y-y.mean())**2)
        res.append((c[0],c[1],r2))
    return np.array(res)
for t0,t1 in [(0,15),(0,30)]:
    rt=fit_dyn(tr,t0,t1); rg=fit_dyn(tg,t0,t1)
    print('steps',t0,t1)
    print('alpha train ', rt[:,0]); print('alpha target', rg[:,0])
    print('beta  train ', rt[:,1]); print('beta  target', rg[:,1])
    print('r2 train', rt[:,2]); print('r2 target', rg[:,2])
for name,d in [('train',tr),('target',tg)]:
    da=np.abs(np.diff(d['actions'],axis=1))
    print(name,'mean |da| steps 0-60', da[:,:60].mean((0,1)).round(2), '\n   steps 150-499', da[:,150:].mean((0,1)).round(2))
```