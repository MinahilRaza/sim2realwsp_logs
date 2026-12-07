HYPOTHESIS: robot0's joint damping is halved in the target environment. A fix must restore the physical closed-loop motion of robot0 (joint positions and velocities). My closed-loop metric was distorted because it also compared the internal "previous setpoint" state, which any compensation changes by design.

Even the exact emulation V2 scored 0.47, worse than no fix, which shows the metric was flawed. In my 21-dim state, the setpoint g is built as q + 0.05·a. Any compensation that adds −K·v to the command changes g by construction, even when the physical motion of q and v matches training exactly. Freezing 14 units also changes the policy's local gains (Jacobians) by 25–30%, which is a real cost of A. I will redo the comparison on the physically meaningful part only: the block of the k-step closed-loop map (k = 1, 4, 8) from initial (q, v) perturbations to final (q, v). That keeps the policy's reading of acc and g internally but scores only the motion. If the metric is now consistent, V2 should come out far better than "orig under target plant", and V1 between them. Then I can rank A, C and E fairly.

```python
def mdist_qv(M, Mref, k=1):
    Mk = np.linalg.matrix_power(Dsc@M@Dinv, k)[:, :14, :14]; Rk = np.linalg.matrix_power(Dsc@Mref@Dinv, k)[:, :14, :14]
    return np.linalg.norm(Mk - Rk, axis=(1,2)) / np.linalg.norm(Rk - np.eye(14)[None], axis=(1,2))
JC = {}
for lab_, OB in [('train', OBS_free_tr), ('target', OBS_free_tg)]:
    J0 = jac_robot0(W, OB); JC[(lab_,'orig')] = J0[:3]
    JC[(lab_,'V2')] = jac_virtual(OB, mode='V2'); JC[(lab_,'V1')] = jac_virtual(OB, mode='V1')
    for name, Wx in cands.items():
        if name != 'orig': JC[(lab_,name)] = jac_robot0(Wx, OB)[:3]
    JC[(lab_,'freeze-only')] = jac_robot0(A_freeze_only, OB)[:3]
def report(lab_, names):
    Mref = closed_loop_M(*JC[(lab_,'orig')], kd=14.14)
    for name in names:
        Mt = closed_loop_M(*JC[(lab_,name)], kd=7.07); Mtr = closed_loop_M(*JC[(lab_,name)], kd=14.14)
        print('%-6s %-12s target-plant qv-dist k1 %.3f k4 %.3f k8 %.3f | train-plant k1 %.3f k4 %.3f k8 %.3f' % (lab_, name,
              *[np.median(mdist_qv(Mt,Mref,k)) for k in (1,4,8)], *[np.median(mdist_qv(Mtr,Mref,k)) for k in (1,4,8)]))
for lab_ in ['train','target']:
    report(lab_, ['orig','V2','V1','A s.87 K2','freeze-only','C s.87','C s.5','E acc-read'])
```