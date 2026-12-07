HYPOTHESIS: The target cube is about 3× heavier. The policy's lift/hold commands include payload compensation sized for the light cube, so heavy cubes stall, sag and slip in marginal grasps. Whether grip force also falls short depends on how a7 maps to finger force, which I am still pinning down.

The direct-mapping gripper model fits poorly (R² = 0.43), and it contradicts the data. During reach the fingers stay fully open (w ≈ 0.08) while a7 averages only around −0.4, which a direct map would turn into a half-open target. The gripper command therefore seems integrated, but faster than the sign-step of 0.01 I remembered. Finger closure during holds is also uncorrelated with recent a7 (corr ±0.07), so within a hold the squeeze does not visibly follow a7. I will compare a few gripper-command models on free finger motion: sign-integrator and linear integrator with several speeds, plus direct mapping, each followed by a fitted first-order lag. This is a data model, and it tells me whether a7's magnitude or only its sign matters. That decides whether "grip harder" is even an available lever. If an integrator fits well, holding squeeze is already saturated whenever a7 is mostly positive, and grip force is not the problem.

```python
def sim_target(a7, mode, s):
    c=0.0; out=np.zeros(len(a7))
    for t in range(len(a7)):
        if mode=='sign': c=np.clip(c+s*np.sign(a7[t]),-1,1)
        elif mode=='lin': c=np.clip(c+s*a7[t],-1,1)
        else: c=a7[t]
        out[t]=0.02-0.02*c
    return out
def fit_model(mode,s,n=40):
    X_=[];Y_=[]
    for i in range(n):
        q1=Otr[i,:,56]; tg_=sim_target(Atr[i,:,7],mode,s); d=np.linalg.norm(Otr[i,:,7:10],axis=1)
        m=np.where(d[:-1]>0.06)[0]
        X_.append(np.stack([tg_[m]-q1[m]],1)); Y_.append(q1[m+1]-q1[m])
    X_=np.concatenate(X_);Y_=np.concatenate(Y_); c,_,_,_=lstsq(X_,Y_,rcond=None)
    return c[0], 1-np.var(Y_-X_@c)/np.var(Y_)
for mode,ss in [('direct',[0]),('sign',[0.01,0.05,0.1,0.2,0.3]),('lin',[0.05,0.1,0.2,0.3,0.5])]:
    for s in ss:
        k,r2=fit_model(mode,s); print(f"{mode:6s} s={s:.2f} k={k:.3f} R2={r2:.3f}")
```