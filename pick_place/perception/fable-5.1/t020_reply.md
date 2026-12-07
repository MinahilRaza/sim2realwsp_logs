HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm white noise to the carton-position observation; the policy reads the carton mainly through the gripper-frame milk_to_eef_pos, so the hand descends ~2 cm off the true carton, knocks or pushes it, and the grasp fails or comes too late.

The diagnostic shows a linear-in-quaternion estimator *can* represent R(q)^T b over the task orientation manifold to 0.55 mm rms (the single-point Taylor slope is just not the best slope over the range), and the four episodes where my current correction is poor are all training failures anyway. Rather than adopting a least-squares fit, I'll try an analytic "distribution-averaged linearisation": slope = mean of the exact Jacobian ∂(R(q)^T b)/∂q over the task-step orientations and intercept = mean of R(q)^T b minus slope·mean(q) (so the correction is unbiased over the distribution). If it approaches the LS floor (rms ≲ 1 mm, grasp-time tail a few mm), I'll replace the Taylor version with it, because it is a cleaner approximation over the whole orientation range the task produces rather than at one pose.

```python
def Jq(q):
    q=q/np.linalg.norm(q); Jm=np.zeros((3,4))
    for k in range(4):
        dq=np.zeros(4); dq[k]=h; Jm[:,k]=(f(q+dq)-f(q-dq))/(2*h)
    return Jm
rng=np.random.default_rng(0)
sub = rng.choice(len(Xq), size=4000, replace=False)
Jbar = np.mean([Jq(Xq[i]) for i in sub], axis=0)
qbar = Xq.mean(0); gbar = Yg.mean(0)
g_avg = lambda q: gbar + (q-qbar)@Jbar.T
res_avg = Yg - g_avg(Xq)
print('avg-linearisation: mean abs', np.abs(res_avg).mean(0), 'rms', np.sqrt((res_avg**2).mean()))
r_A = pre10_res(g_avg)
print('pre-grasp residual quantiles (mm) avg-lin:', np.round(np.quantile(r_A,[0.5,0.9,0.95,1])*1000,1))
print('Jbar\n', Jbar, '\nJ(q0)\n', J, '\nLS slope\n', coef[:4].T)
# target obs check of the estimator (uses actual target orientations)
exg = G_tg.reshape(-1,3); print('target all-steps rms: Taylor', np.sqrt(((exg-(f0+(Otg[...,52:56].reshape(-1,4)-q0)@J.T))**2).mean()), ' avg-lin', np.sqrt(((exg-g_avg(Otg[...,52:56].reshape(-1,4)))**2).mean()))
```