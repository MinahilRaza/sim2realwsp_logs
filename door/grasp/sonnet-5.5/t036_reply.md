HYPOTHESIS: the finger yield is set by the load against a weaker finger (a force balance), not by the gripper command. The corrected regression shows no effect of the command c on the yield once I control for q1 at turn completion (train b_c = −0.0007 ± 0.0016, target +0.0056 ± 0.0053), while the environment effect is +0.0097 ± 0.0012 (about 1 cm more finger yield in the target). My earlier dose-response was confounded by q1_t, so I drop the "stronger a7" idea.

If the yield is a force balance (finger spring force equals the hand's push), then the lever of the policy that matters is the arm's push during the early pull. I'll test whether the yield depends on the commanded arm action in the window just after turn completion, controlling for q1_t and the environment. For each joint I take the mean action in the window and see how it relates to the yield, plus the hand's world-frame y velocity as a physical proxy.

```python
def push_feats(O,A,S,eps,env):
    rows=[]
    for i in eps:
        t=S[i,1]
        if t<12 or t+45>=500: continue
        w=slice(t,t+20)
        am=A[i,w,:7].mean(0)
        hand_vy=(O[i,t+20,50]-O[i,t,50])/20*1000   # mm/step
        hand_vx=(O[i,t+20,49]-O[i,t,49])/20*1000
        rows.append(dict(ep=i,env=env,q1_t=O[i,t,60],ymean=O[i,t+10:t+40,60].mean()-O[i,t,60],amag=np.linalg.norm(A[i,w,:7],axis=1).mean(),
                         hvy=hand_vy,hvx=hand_vx,**{f'a{j}':am[j] for j in range(7)}))
    return pd.DataFrame(rows)
P=pd.concat([push_feats(O_tr,A_tr,S_tr,range(100),0),push_feats(O_tg,A_tg,S_tg,range(20),1)],ignore_index=True)
print(P[['q1_t','ymean','amag','hvy','hvx']+[f'a{j}' for j in range(7)]].describe().loc[['mean','std']].round(4).to_string())
for xs in [['q1_t','env','amag'],['q1_t','env','hvy'],['q1_t','env','hvy','amag']]:
    b,se,r2=ols_fit(P,'ymean',xs); print(xs,"R2=%.2f"%r2, {k:f"{bb:+.4f}±{ss:.4f}" for k,bb,ss in zip(['int']+xs,b,se)})
b,se,r2=ols_fit(P,'ymean',['q1_t','env']+[f'a{j}' for j in range(7)]); print("per-joint:",{k:f"{bb:+.3f}±{ss:.3f}" for k,bb,ss in zip(['int','q1_t','env']+[f'a{j}' for j in range(7)],b,se)},"R2=%.2f"%r2)
# by env: mean hand vy and amag in the window
print(P.groupby('env')[['amag','hvy','hvx','ymean']].mean().round(4))
```