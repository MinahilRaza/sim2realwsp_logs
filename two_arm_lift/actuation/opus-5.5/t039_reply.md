HYPOTHESIS: robot0's joint damping is halved in the target environment. Besides making its motion faster and underdamped, this inflates the joint_acc readings the policy relies on: robot0's early-step acc std is 0.64–1.07 in the target vs 0.31–0.52 in training, and it is not explained by the simple controller model. The policy therefore also misreads its own state.

The teacher-forced checks explain the rollout drift. Freezing the gripper fields changes the actions by 0.19 on average (the fingers move during the approach), the FK recompute is exact (0.0005), and the acceleration model costs 0.026 in training and 0.059 in the target. More importantly, the joint_acc observation of target robot0 does not follow kp·(goal − q) − kd·v (R² −0.22 to 0.25 on j1–j3, vs 0.70–0.94 in training), and its spread is roughly doubled. Because a 1-std change in joint_acc moves the actions by about 0.12, this perception channel may matter as much as the dynamics. I will characterise the target joint_acc observation by regressing it, in early free-motion steps, on the candidate terms: goal error (goal − q), v, v_prev, and the current and previous commands. I will do this for target robot0 and, as a check, training robot0 and target robot1. An identifiable extra term, for example an oscillating within-step component tied to the commanded jump, would show what the policy misreads and whether an input-side correction is justified. If the extra variance is unstructured, it argues for keeping the fix on the action side.

```python
def acc_regress(d, r, tmax=20):
    R_ = ROB[r]; o_ = d['obs'][:, :tmax+1]; q=o_[:,:,R_['q']]; v=o_[:,:,R_['v']]; acc=o_[:,:,R_['a']]; u=0.05*d['actions'][:,:tmax+1,R_['ao']:R_['ao']+7]
    out=[]
    for j in range(7):
        # sample t = 2..tmax ; acc observed at t (after step t-1)
        T_ = np.arange(2, tmax+1)
        e_ = (q[:,T_-1,j] + u[:,T_-1,j] - q[:,T_,j]).ravel(); vt = v[:,T_,j].ravel(); vp = v[:,T_-1,j].ravel()
        up = u[:,T_-1,j].ravel(); upp = u[:,T_-2,j].ravel(); y = acc[:,T_,j].ravel()
        X = np.stack([e_, vt, vp, up, upp, np.ones_like(e_)],1)
        c,_,_,_ = np.linalg.lstsq(X, y, rcond=None); r2 = 1-((y-X@c)**2).mean()/y.var()
        X2 = np.stack([e_, vt, np.ones_like(e_)],1); c2,_,_,_ = np.linalg.lstsq(X2, y, rcond=None); r2b = 1-((y-X2@c2)**2).mean()/y.var()
        out.append((j, r2b, r2, *c[:5]))
    return out
for name, d, r in [('train', tr, 0), ('target', tg, 0), ('target', tg, 1)]:
    print(name, 'robot', r, ' (R2 with [e,v] | R2 with [e,v,v_prev,u_prev,u_prev2] ; coeffs e, v, v_prev, u_prev, u_prev2)')
    for row in acc_regress(d, r): print('   j%d  R2 %.3f | %.3f  coef %8.2f %7.2f %7.2f %8.2f %8.2f' % row)
# example time series target ep0 j1
e=0; j=1; print('target ep0 j1 recorded acc t=1..12:', np.round(tg['obs'][e,1:13,48],3)); print('   v:', np.round(tg['obs'][e,1:13,41],3)); print('   a:', np.round(tg['actions'][e,0:12,1],2))
```