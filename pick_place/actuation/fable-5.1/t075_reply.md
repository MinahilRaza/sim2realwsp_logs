HYPOTHESIS: the policy reads the task phase/gripper timing from the joint-velocity pattern; the target arm (kp≈20 vs 50, 2-step delay) produces 0.72× velocities, out of the training range, so the policy closes too high and off-centre; the velocity rescale fixes the timing, and a closed-loop replay model is needed to judge lateral precision and compare alternatives.

The end-of-step acceleration of the fitted impedance model reproduces the recorded joint_acc reasonably (corr 0.91 train / 0.81 target), which is adequate for an input the policy reads as a noisy cue. The finger servo fit failed (parameters stuck at bounds), so I will instead model the finger velocity directly as a linear ARX with the sign of the (possibly delayed) gripper command — Δf_{t+1} = ρ·Δf_t + κ·sign(a7_{t−k}) + c on contact-free samples — and read off the best lag k per environment and the fit quality; I also print a raw finger/command segment to sanity-check the behaviour (finger speed ramps and saturation at the 0.04 open limit).

```python
def finger_arx(o,a,K=4,n=None):
    f=o[:,:,gq][...,0]; dist=np.linalg.norm(o[:,:,mp]-o[:,:,ep_pos],axis=-1); T=f.shape[1]
    df=np.diff(f,axis=1)  # df[:,t] = f[t+1]-f[t]
    rows=[];ys=[]
    for t in range(K+1,T-2):
        m=(dist[:,t]>0.07)&(f[:,t]<0.0395)&(f[:,t]>0.001)   # free motion, away from limits
        if m.sum()==0: continue
        feats=[df[m,t-1]]+[np.sign(a[m,t-k,7]) for k in range(K)]+[np.ones(m.sum())]
        rows.append(np.stack(feats,1)); ys.append(df[m,t])
    X=np.concatenate(rows); y=np.concatenate(ys)
    coef,_,_,_=np.linalg.lstsq(X,y,rcond=None); pred=X@coef; r2=1-((y-pred)**2).sum()/((y-y.mean())**2).sum()
    return np.round(coef,5), round(float(r2),3), len(y)
print('df_{t} = rho*df_{t-1} + sum_k kappa_k sign(a7_{t-k}) + c ; coef order [rho, k0,k1,k2,k3, c]')
print('train :', finger_arx(tr['obs'],tr['actions']))
print('target:', finger_arx(tg['obs'],tg['actions']))
e=9; print('train ep9 steps 55-80: a7 / finger'); print(np.round(tr['actions'][e,55:80,7],1)); print(np.round(tr['obs'][e,55:80,gq][:,0],4))
e=9; print('target ep9 steps 68-95: a7 / finger'); print(np.round(tg['actions'][e,68:95,7],1)); print(np.round(tg['obs'][e,68:95,gq][:,0],4))
```