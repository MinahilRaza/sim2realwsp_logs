HYPOTHESIS: The target environment has a ~2-step (100 ms) latency, either in actions or in observations, so the policy's feedback loop runs on stale information. That slows reaching and turning, and in about half the episodes the handle-turn/door-pull phase breaks down.

A pure 2-step delay explains free-space joint motion best (R² 0.90–0.98 vs ≤0.95 for other delays or EMA smoothing). A delay of 2 in the action channel and a delay of 2 in the observation channel would produce the same regression signature. The recorded rewards and is_success flags are computed from the true state after each step, so I can tell them apart. If observations are delayed, rewards[t] will match the reward recomputed from obs[t+1+d]. If actions are delayed, it will match obs[t+1], as in training. I'll recompute the shaped reward from observations at several offsets in both datasets. I'll also refit dynamics coefficients on the target with a delay of 2 to see whether gains are otherwise unchanged.

```python
def rew_from_obs(o):
    d=np.linalg.norm(o[...,10:13],axis=-1)
    reach=0.25*(1-np.tanh(10*d)); turn=np.minimum(0.25,0.25*np.abs(o[...,13])/(np.pi/2))
    r=reach+turn; r=np.where(o[...,6]>0.3,1.0,r); return r
for name,D in [('train',tr),('target',tg)]:
    R=D['rewards'][:20]; ro=rew_from_obs(D['obs'][:20])
    errs=[]
    for off in range(0,5):
        # rewards[t] vs ro[t+off]
        a=R[:,:500-off]; b=ro[:,off:]
        errs.append(np.abs(a-b).mean())
    print(name,'mean|r - f(obs[t+off])| off=0..4', np.round(errs,5))
    S=D['is_success'][:20]; h=D['obs'][:20,:,6]>0.3
    print(name,'is_success agreement', [ (S[:,:500-off]==h[:,off:]).mean().round(4) for off in range(5)])
# refit dynamics on target with delay 2
for j in J:
    X,y=build(tg,20,5,60,j,shift(A,2)); c,_,_,_=np.linalg.lstsq(X,y,rcond=None)
    print(j,'train coef',coef[j].round(4),'target(delay2) coef',c.round(4))
```