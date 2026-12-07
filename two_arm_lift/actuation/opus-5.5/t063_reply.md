HYPOTHESIS: Robot0's joint damping in the target environment is about half the training value, so robot0 moves too fast and overshoots, disturbing the pot during reach, grasp and hold.

The per-joint model is only moderately accurate. Its end-effector error grows to 1.4-1.7 cm by step 8 and 2-3.5 cm by step 15, while the plant effect itself is 2.1 cm and 5.4 cm. Point-by-point trajectory comparisons over long horizons would therefore be noisy. Aggregate statistics such as peak joint speed and overshoot toward the pot should still show the size of each candidate's effect.

The cleanest test uses the 100 training initial states at step 0, which are identical in both environments. I will roll out 40 steps (2 s, covering the reach) for six cases:
- the original policy on the training plant (reference);
- on the target plant: the original, A, A with s=1, and gain-only C;
- A on the training plant (cost in the training environment).

For each I measure peak robot0 joint speed, the farthest the gripper moves past its handle toward the pot centre (a proxy for pushing, since the model has no contact), the step at which the gripper first comes within 5 cm of the handle, and the distance of the gripper path from the reference. If A on the target plant brings speed and overshoot back near the reference while the original does not, the nonlinear model confirms the linearised result, including the effect of saturation.

```python
def approach_stats(Wx, P_r0, n=40, eps=range(100), D=tr):
    pk, pen, trc, paths = [], [], [], []
    for e in eps:
        o0 = D['obs'][e, 0]
        trj = model_rollout_pj(Wx, o0, P_r0, PJr1, n=n)
        v = trj[:, 40:47]; eef = trj[:, 54:57]; h0p = o0[7:10]; pc = o0[0:3]
        u_ = (pc - h0p); u_[2] = 0; u_ /= np.linalg.norm(u_)
        pen.append(((eef - h0p) @ u_).max())
        pk.append(np.abs(v).max())
        d0_ = np.linalg.norm(eef - h0p, axis=1); hit = np.where(d0_ < 0.05)[0]
        trc.append(hit[0] if len(hit) else n+1)
        paths.append(eef)
    return np.array(pk), np.array(pen), np.array(trc), np.array(paths)
cases = [('orig  train-plant (ref)', W, PJr0), ('orig  target-plant', W, PJt0), ('A     target-plant', A_, PJt0),
         ('A s=1 target-plant', A1, PJt0), ('C.87  target-plant', build_C(0.87), PJt0), ('A     train-plant', A_, PJr0)]
RES = {}
for nm_, Wx_, P_ in cases:
    RES[nm_] = approach_stats(Wx_, P_)
ref_paths = RES['orig  train-plant (ref)'][3]
for nm_, (pk, pen, trc, paths) in RES.items():
    dist = np.linalg.norm(paths - ref_paths, axis=2).mean(1)
    print('%-24s peak|v| med %.3f p90 %.3f | overshoot past handle (cm) med %.2f p90 %.2f | reach<5cm step med %4.1f (never %d) | path dist to ref med %.2f cm'
          % (nm_, np.median(pk), np.quantile(pk, .9), 100*np.median(pen), 100*np.quantile(pen, .9), np.median(trc), (trc > 40).sum(), 100*np.median(dist)))
```