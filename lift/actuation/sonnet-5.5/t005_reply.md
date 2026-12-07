HYPOTHESIS: the target environment applies the policy's actions with a delay of about 2 control steps, so each action acts on a state two steps later than the one the policy saw.

A delay of 2 explains the target motion best, but R² is only 0.83–0.86 against 0.998 in training, so something else may differ too (a non-integer delay, a filter, or a gain change). I'll fit a free lag profile on the target, check the gripper channel, and check whether the response gain per unit action matches training.

```python
# free lag profile: dq[t] ~ sum_{k=0..4} c_k a[t-k] + b dq[t-1], per joint, on train and target
def lagfit(dq,a,j,K=5,t0=8):
    ts=np.arange(t0,dq.shape[1])
    X=np.stack([a[:,ts-k,j] for k in range(K)]+[dq[:,ts-1,j]],-1).reshape(-1,K+1)
    y=dq[:,ts,j].reshape(-1)
    c=np.linalg.lstsq(X,y,rcond=None)[0]; p=X@c
    return c, 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
for nm,dq,a in (("train",dq_tr,a_tr),("target",dq_g,a_g)):
    print(nm)
    for j in range(7):
        c,r2=lagfit(dq,a,j); print(" j",j,(c*1000).round(2),"R2",round(r2,3))
# gripper: action 7 vs finger qpos change
g_tr=O_tr[:,:,56]; g_tg=O_tg[:,:,56]
ga_tr=A_tr[:,:,7]; ga_tg=A_tg[:,:,7]
# time of first gripper close command (a7>0) and time when finger qpos starts to change
def first_idx(x): 
    w=np.where(x)[0]; return w[0] if len(w) else -1
print("first a7>0, train(0-19):",[first_idx(ga_tr[e]>0) for e in range(20)])
print("first a7>0, target    :",[first_idx(ga_tg[e]>0) for e in range(20)])
# finger qpos starts changing (relative to its value at t=0 -> drop > 0.001)
def first_change(g): return [first_idx(np.abs(g[e]-g[e,0])>0.0015) for e in range(g.shape[0])]
print("finger change train :",first_change(g_tr[:20]))
print("finger change target:",first_change(g_tg))
```