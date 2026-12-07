HYPOTHESIS: closing the gripper a few steps later (while the approach is still converging in x and still descending in z) would improve the grasp in both axes, and this is the simplest lever against marginal grasps that a heavier cube pulls out.

Two things hold. First, hold-phase g2c x is strongly tied to cube position (corr 0.73, slope about 0.43, bias about -9 mm): the policy under-tracks x by an equilibrium offset and does not reach the cube centre when the cube is on the -x side. Second, within episodes where x is fine (above -18 mm), shallow holds (z below -6 mm) have 35% bad outcomes versus 4% for deeper ones. Both axes are still converging at closing time, so a modest closing delay should help. I'll test in the 100 training episodes whether later closers are really better (bad rate vs closing step, with a logistic regression for z_c, x_c and tc, as analysis only) and how the hand state would change with a delay of n steps (using the recorded post-closing trajectory of z and x as an estimate).

```python
from sklearn.linear_model import LogisticRegression
C['tcb']=pd.cut(C.tc,[70,82,85,88,91,100])
g=C.groupby('tcb',observed=True); o=g[['z_c','x_c10','bad']].mean().round(2); o['n']=g.size(); print(o)
# hand state evolution relative to close time: median z (g2c) and x at tc+k, k=0..20, across eps
ks=[0,3,6,9,12,15,20]
gz_k=np.array([[tr['obs'][e,int(C.tc[e])+k,9]*1000 for k in ks] for e in range(100)])
gx_k=np.array([[tr['obs'][e,int(C.tc[e])+k,7]*1000 for k in ks] for e in range(100)])
print('mean g2c z (mm) at tc+k', dict(zip(ks, gz_k.mean(0).round(1)))); print('std', dict(zip(ks, gz_k.std(0).round(1))))
print('mean g2c x (mm) at tc+k', dict(zip(ks, gx_k.mean(0).round(1)))); print('std', dict(zip(ks, gx_k.std(0).round(1))))
# is the hand motion after tc driven by closing (fingers) or by approach? compare eps with later tc: z at fixed absolute time
lo=C.tc<=84; hi=C.tc>=90
print('z_c10 early closers %.1f vs late closers %.1f'%(C.z_c10[lo].mean(), C.z_c10[hi].mean()), ' bad: %.2f vs %.2f (n %d,%d)'%(C.bad[lo].mean(), C.bad[hi].mean(), lo.sum(), hi.sum()))
X=np.column_stack([C.z_c, C.x_c10, C.tc]); Xs=(X-X.mean(0))/X.std(0)
lr=LogisticRegression(C=10).fit(Xs, C.bad.astype(int)); print('logit coefs (z_c, x_c10, tc) standardized:', lr.coef_.round(2))
lr2=LogisticRegression(C=10).fit(Xs[:,:2], C.bad.astype(int)); print('logit coefs (z_c, x_c10):', lr2.coef_.round(2))
```