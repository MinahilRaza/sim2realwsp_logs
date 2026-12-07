HYPOTHESIS: The target environment delays all 8 action channels by 2 control steps (the gripper included) and has an arm servo about half as stiff (kp ≈ 20-24). The policy's fast derivative feedback, which acts like damping on the finger and joint velocities read from gripper_qvel, joint_vel and joint_acc, becomes a delayed feedback loop that oscillates. The fingers swing open and closed with a period of about 9 steps, and the joints move in 3-5-step blocks, so the hand reaches the carton misaligned and with partly closed fingers.

The raw gripper trace settles the gripper's delay. In training the finger moves on the very step the open command is issued (+0.75 mm at t = 0). In the target the first two steps show no motion and the identical profile (+0.76, +2.00, +2.87, +3.37 mm) starts at t = 2. Sign flips of a7 also reach the finger 2 steps later. The trace also shows that the policy regulates the finger velocity. In training a7 hovers near 0 and flips toward "close" when the opening velocity is high (e.g. +0.04 at 37 mm/s), a damping loop. In the target that loop lags and oscillates: the finger reverses at about 30 mm, reopens and reverses again. Next I'll fit a second-order finger model, df[t] = p·df[t-1] + q·(target - f1) with the target from the integrated sign(a7) at the measured delay, on pre-contact steps away from the joint limits. A good fit (R² > 0.9) with the same p and q in both environments would mean the gripper itself is unchanged apart from the delay, and gives me the gripper part of a loop model.

```python
def finger_model_data(obs, act, d, pf, E):
    c = recon_c(act[:E], d)
    f = obs[:E,:,60]; X=[]; y=[]
    for e in range(E):
        gr = pf[e,1] if pf[e,1]>=0 else 499
        # stop also at first time fingers are blocked (opening < 50mm while closing far from target)
        for t in range(1, min(gr, 498)):
            tgt = 0.02*(1 - c[e, t+1])
            if f[e,t] > 0.0395: continue   # at open limit
            X.append([f[e,t]-f[e,t-1], tgt - f[e,t]]); y.append(f[e,t+1]-f[e,t])
    return np.array(X), np.array(y)
for d in [0,1,2,3]:
    for nm, o, a, pfx, E in [('train', obs_tr, act_tr, tr['phase_first_step'], 40), ('target', obs_tg, act_tg, tg['phase_first_step'], 20)]:
        X, y = finger_model_data(o, a, d, pfx, E)
        co,*_ = np.linalg.lstsq(X, y, rcond=None); r = y - X@co
        print(nm, 'd',d,'p,q', co.round(3), 'R2', round(1-r.var()/y.var(),3), 'n', len(y))
```