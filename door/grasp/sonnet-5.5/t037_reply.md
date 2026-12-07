HYPOTHESIS: the finger yield is a force balance (a softer finger in the target), and the policy's end-phase response to the resulting off-distribution finger readings (pulling about 15% less) is what lowers the final hinge in marginal episodes. A fix on the policy side would restore the end-phase pull to its training level.

The per-joint regression of the yield on arm actions is probably confounded: tiny action changes (0.02–0.05) cannot physically move a finger by 5 mm through a force balance. I will not build an edit on it. Instead I'll test whether the final-hinge gap between environments is mediated by the end-phase pull magnitude. If the environment effect on the final hinge shrinks to near zero once I control for the late |a|, then the mediation holds and restoring the pull is the right lever. I'll regress final hinge on |a|, handle spring-back and environment in the opened episodes.

```python
E2=pd.concat([E_tr.assign(env=0),E_tg.assign(env=1)],ignore_index=True)
E2=E2[E2.hinge>0.2].copy()
E2['sb']=1.5708-E2.handle.abs()
print("n opened:",len(E2), E2.groupby('env')[['hinge','|a|','sb','q1','a7']].mean().round(3).to_string())
for xs in [['env'],['env','|a|'],['env','|a|','sb'],['env','|a|','sb','q1','h2e_y']]:
    b,se,r2=ols_fit(E2,'hinge',xs); print(xs,"R2=%.2f"%r2,{k:f"{bb:+.4f}±{ss:.4f}" for k,bb,ss in zip(['int']+xs,b,se)})
# robust: use only episodes with hinge<0.395 (equilibrium below limit)
E3=E2[E2.hinge<0.395]
print("n below limit",len(E3),"by env",E3.env.value_counts().to_dict())
for xs in [['env','|a|'],['env','|a|','sb']]:
    b,se,r2=ols_fit(E3,'hinge',xs); print("below-limit",xs,"R2=%.2f"%r2,{k:f"{bb:+.4f}±{ss:.4f}" for k,bb,ss in zip(['int']+xs,b,se)})
# what the policy would do at end with train-like fingers: predicted |a| shift
print("end-phase |a|: train %.3f target %.3f ; counterfactual(fingers) target %.3f"%(summ(a_r)['arm_norm'],summ(a_t)['arm_norm'],np.linalg.norm(act(Wd,cf(Ot,[slice(60,62)]))[:,:7],axis=1).mean()))
```