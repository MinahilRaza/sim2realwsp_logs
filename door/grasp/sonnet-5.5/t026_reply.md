HYPOTHESIS: in the target the grasp is pinned in an unfamiliar finger configuration (q1 at its 0.04 limit, q2 ≈ 0), which is outside the training range. The policy reads these two finger-position inputs and responds by pulling about 15% less hard and closing less (a7 0.39 against 0.56). That makes the final hinge sag and creates the fall-back risk.

The counterfactual passes are clear. Putting training-like finger positions into the target end-phase observations restores most of the action (arm norm 1.052 → 1.175, a7 0.387 → 0.56, against 1.239 and 0.577 in training). Changing handle_to_eef, handle_qpos, hinge or the velocities does almost nothing. Next I'll open up the network to see which hidden units mediate that finger dependence: the h0 units with large weights on the finger inputs, their change under the counterfactual, and how much of the output change goes through them.

```python
Wn={n:load_original(n) for n in NAMES}
W0,b0,W1,b1,W2,b2=[Wn[n] for n in ['W0','b0','W1','b1','W2','b2']]
print("NORM keys", {k:np.asarray(v).shape for k,v in NORM.items()}, "clip", NORM['clip_obs'], "eps",NORM['epsilon'])
sd=np.sqrt(NORM['obs_var']+NORM['epsilon']); mean=NORM['obs_mean']
print("gripper_qpos mean/sd:", mean[60:62].round(4), sd[60:62].round(4), " qvel sd", sd[62:64].round(4))
print("normalised target end q1,q2:", ((Ot[:,60]-mean[60])/sd[60]).mean().round(2), ((Ot[:,61]-mean[61])/sd[61]).mean().round(2), "| train end:", ((Or[:,60]-mean[60])/sd[60]).mean().round(2), ((Or[:,61]-mean[61])/sd[61]).mean().round(2))
Ot_cf=cf(Ot,[slice(60,62)])
x,p0,h0a,p1,h1a,oa=policy_forward(Wn,Ot); x2,p02,h0b,p12,h1b,ob=policy_forward(Wn,Ot_cf)
dh0=(h0b-h0a).mean(0); dh1=(h1b-h1a).mean(0)
print("mean |dh0| over units:", np.abs(dh0).mean().round(4), "max", np.abs(dh0).max().round(3), " #units |dh0|>0.1:", (np.abs(dh0)>0.1).sum(), ">0.3:", (np.abs(dh0)>0.3).sum())
print("mean |dh1|:", np.abs(dh1).mean().round(4), "#>0.1:", (np.abs(dh1)>0.1).sum())
# output change decomposition by h1 unit (arm norm direction): contribution to a7 and to arm
d_out=(ob-oa).mean(0); print("mean d_out (pre-clip):",d_out.round(3))
contrib=W2*dh1[None,:]   # [8,256]
order=np.argsort(-np.abs(contrib[7]))[:10]
print("top h1 units for a7 change:", order.tolist(), contrib[7][order].round(3).tolist(), " sum of top10:",contrib[7][order].sum().round(3)," total:",contrib[7].sum().round(3))
# for arm: contribution along mean-change direction
arm_dir=d_out[:7]/np.linalg.norm(d_out[:7]); proj=(contrib[:7]*arm_dir[:,None]).sum(0)
order2=np.argsort(-np.abs(proj))[:10]; print("top h1 units for arm change:",order2.tolist(),proj[order2].round(3).tolist(),"sum top10",proj[order2].sum().round(3),"total",proj.sum().round(3))
# h0 level: weights on finger inputs and dh0
w_f=np.abs(W0[:,60])+np.abs(W0[:,61]); o=np.argsort(-np.abs(dh0))[:12]
print("top h0 by |dh0|:",o.tolist()); print(" dh0",dh0[o].round(3).tolist()); print(" W0[:,60]",W0[o,60].round(2).tolist()); print(" W0[:,61]",W0[o,61].round(2).tolist())
```