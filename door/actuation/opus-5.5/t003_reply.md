HYPOTHESIS: The target arm moves more slowly or weakly per action (a different actuation or dynamics response), so reaching and turning take about 1.5× longer, and in 9/20 episodes the handle stalls near 1.1 rad with the gripper opened.

Every target episode is delayed: reach ~68 vs ~47 steps, handle-turn ~145 vs ~95 steps. The failures all show the handle stuck at ~1.03–1.16 rad (vs 1.57 in training), the hinge barely moving (~0.04 rad), and the gripper fully open at the end. So the failure happens in the turn/pull phase after a slow approach. Next I'll quantify the action→motion mapping in both environments by regressing per-step joint displacement on the commanded action per joint, using the early free-space phase where there is no contact. If the gain (dq per unit action) is lower in the target, that confirms an actuation difference, and its pattern across joints (uniform vs joint-specific) tells me what kind. I'll also compare joint velocities and accelerations for the same actions.

```python
def dyn_fit(D, E, t0=0, t1=40):
    O=D['obs']; A=D['actions']
    res=[]
    for j in range(7):
        q=O[:E,:,14+j]; 
        dq = q[:,t0+1:t1+1]-q[:,t0:t1]          # displacement after action t
        a = A[:E,t0:t1,j]
        x=a.ravel(); y=dq.ravel()
        k = (x@y)/(x@x)
        # also with lagged velocity term
        v = O[:E,t0:t1,35+j].ravel()
        X=np.stack([x,v*0.05,np.ones_like(x)],1)
        c,_,_,_=np.linalg.lstsq(X,y,rcond=None)
        r2 = 1-((y-X@c)**2).sum()/((y-y.mean())**2).sum()
        res.append(dict(j=j,k_simple=k/0.05, c_a=c[0]/0.05, c_v=c[1], c0=c[2], r2=r2, a_rms=np.sqrt((x**2).mean())))
    return pd.DataFrame(res)
print('TRAIN'); print(dyn_fit(tr,20).round(4).to_string())
print('TARGET'); print(dyn_fit(tg,20).round(4).to_string())
# compare actions in the first 10 steps (same initial state)
print('action diff step0', np.abs(tr['actions'][:20,0]-tg['actions'][:20,0]).max())
print('obs diff step0', np.abs(tr['obs'][:20,0]-tg['obs'][:20,0]).max(axis=0).round(4))
```