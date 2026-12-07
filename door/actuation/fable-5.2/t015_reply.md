HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50, so unsaturated joint commands deliver 60% of their training force; the gripper then loses turning efficiency on the handle, the posture runs ahead, the policy's posture schedule backs off joint 1 and leaves joint 0 at half command, and the handle stalls near 1.09 rad, with a delay-induced oscillation of the rate-feedback loops superimposed.

The plant constants check out against data for both environments (position constants C and E fitted 0.034/0.002 vs theory 0.035/0.0025 in training and 0.038/0.002 vs 0.038/0.0016 in target), and the joint_acc observation agrees with the controller model (correlation 0.86-0.88, slope 0.91-0.96), so the acceleration input does carry the currently applied command. The regression Jacobian of the end-effector is confounded (it assigns 0.58 m/rad of height to the last wrist joint, which is physically impossible), so I will not use it for multi-joint analysis. A simpler and safer question can be answered per joint: with the measured velocity feedback gains (2 to 8 per rad/s), does a delay-2 velocity loop oscillate, what happens if I raise the output gain by 50/30, and does feeding the policy a velocity extrapolated with the observed acceleration, or a reduced velocity reading, restore damping? I will compute the closed-loop roots of the single-joint loop for these cases; the training loop must come out well damped and the target loop must show a period near 7 for the model to be credible.

```python
def loop_roots(PL, delay, K, s=1.0, tau_a=0.0, gamma=1.0, with_acc=True):
    # single joint, free space. state: [v(t), v(t-1), ubuf...] ; command applied at t is a(t-delay)
    # policy: a(t) = -K * gamma * (v(t) + tau_a * acc(t)),  env scales by s (output gain edit)
    # acc(t) = kp*(0.05*u_prev - xend) - kd*v(t), xend = C*v(t-1) + E*u_prev, u_prev = command applied during step t-1 (already scaled by s)
    A, B, C, E, kp, kd = PL['A'], PL['B'], PL['C'], PL['E'], PL['kp'], PL['kd']
    # state vector x = [v(t), v(t-1), u_prev, pend_1 ... pend_delay] where pend_1 is applied next (at t), pend_delay newest
    n = 3 + delay
    F = np.zeros((n, n))
    # policy output at t (scaled): a = -s*K*gamma*(v + tau_a*acc)
    pol = np.zeros(n)
    acc_row = np.zeros(n); acc_row[0] = -kd; acc_row[1] = -kp * C; acc_row[2] = kp * (0.05 - E)
    pol += -s * K * gamma * (np.eye(n)[0] + tau_a * acc_row)
    if delay == 0:
        u_now = pol
    else:
        u_now = np.eye(n)[3]
    F[0] = A * np.eye(n)[0] + B * u_now          # v(t+1)
    F[1] = np.eye(n)[0]                          # v(t)
    F[2] = u_now                                 # u_prev for next step
    for i in range(delay):
        F[3 + i] = np.eye(n)[4 + i] if i < delay - 1 else pol
    ev = np.linalg.eigvals(F)
    k = np.argmax(np.abs(ev)); lam = ev[k]
    period = 2 * np.pi / abs(np.angle(lam)) if abs(np.angle(lam)) > 1e-6 else np.inf
    return abs(lam), period

print('Single-joint velocity loop: dominant root magnitude (>=1 means sustained oscillation) and period in steps')
for K in (2.4, 3.9, 5.7, 8.3):
    r_tr = loop_roots(PL_TR, 0, K)
    r_tg = loop_roots(PL_TG, 2, K)
    r_tg_s = loop_roots(PL_TG, 2, K, s=5 / 3)
    r_tg_s127 = loop_roots(PL_TG, 2, K, s=1.27)
    print(f'K={K:4.1f} | train {r_tr[0]:.2f} (T={r_tr[1]:.1f}) | target {r_tg[0]:.2f} (T={r_tg[1]:.1f}) | target, output x1.27 {r_tg_s127[0]:.2f} (T={r_tg_s127[1]:.1f}) | target, output x5/3 {r_tg_s[0]:.2f} (T={r_tg_s[1]:.1f})')

print('\nWith output x5/3 in target: effect of acceleration-based velocity look-ahead tau_a (s) and of reduced velocity reading gamma')
for K in (3.9, 8.3):
    for tau_a in (0.0, 0.03, 0.06, 0.09):
        r = loop_roots(PL_TG, 2, K, s=5 / 3, tau_a=tau_a)
        print(f'  K={K:4.1f} tau_a={tau_a:.2f}: |root|={r[0]:.2f} T={r[1]:.1f}', end=' ;')
    print()
    for g in (1.0, 0.75, 0.5, 0.35):
        r = loop_roots(PL_TG, 2, K, s=5 / 3, gamma=g)
        print(f'  K={K:4.1f} gamma={g:.2f}: |root|={r[0]:.2f} T={r[1]:.1f}', end=' ;')
    print()
```