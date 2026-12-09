HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the pose the policy commands, which never happens with the body frozen.

Adding play on the shoulder pitch helps only at goal 3, where the offline loop now matches the robot (fingertip speed 0.26 against 0.21 m/s, wrist roll action std 0.13 against 0.11). At goals 0, 1 and 2 it still grows into a large oscillation of the shoulder and elbow that the robot never shows, so the offline loop remains more unstable than the real arm and I will treat it only as a pessimistic test, not as a predictor of success. That means the fix should not depend on a finely tuned stability margin; it should reduce the fast feedback enough to be stable by a wide margin. To design that, I need the policy's feedback gains in numbers. Next I will linearise the policy at static hold points by finite-difference forward passes and report the low-frequency position loop gain (joint target change per joint position change, including the path through the error), the velocity gains (joint target change per unit joint velocity), and the gain from its own action history. If the position loop gain is below 1 in all directions, the velocity feedback is not needed for stability and reducing it is safe in principle.

```python
def static_obs(q6, target_b, a9, f1x=0.0, base=None):
    q7 = np.r_[q6, f1x]; tip, _ = fk(q7)
    frame = np.r_[q7 - DEFQ, np.zeros(7), target_b, 5.0*(np.asarray(target_b) - tip), np.zeros(3)]
    b = np.r_[np.zeros(6), [0, 0, -1.0], [0, 0, 0.52]] if base is None else base
    return np.r_[b, np.tile(frame, 6), np.tile(a9, 10)]
def fixed_point(Wd, target_b, q0, a0, iters=600, alpha=0.15, f1x=0.0, base=None):
    q = np.array(q0, float); a = np.array(a0, float)
    for it in range(iters):
        a = np.clip(fwd(Wd, static_obs(q, target_b, a, f1x, base)), -3, 3)
        dq = np.clip(CENTER + np.clip(a[:6], -1, 1)*HALF, LO, HI) - q; q = q + alpha*dq
    return q, a, np.asarray(target_b) - fk(np.r_[q, f1x])[0], np.abs(dq).max()
def jac(Wd, x0, eps=1e-3):
    X = np.tile(x0, (480, 1)); idx = np.arange(240)
    X[idx, idx] += eps; X[240 + idx, idx] -= eps
    Y = fwd_batch(Wd, X); return ((Y[:240] - Y[240:])/(2*eps)).T          # [9, 240]
def fidx(h, kind):
    b = 12 + 23*h
    return {'q': np.arange(b, b+7), 'qd': np.arange(b+7, b+14), 'tgt': np.arange(b+14, b+17), 'err': np.arange(b+17, b+20), 'tv': np.arange(b+20, b+23)}[kind]

HOLD = {}
for k in range(100):
    n = LR[k]
    HOLD[k] = dict(q=R['arm_q'][k, n-50:n].mean(0).astype(float), a=R['actions'][k, n-50:n].mean(0).astype(float),
                   tgt=R['obs'][k, n-50:n, b5+14:b5+17].mean(0).astype(float), f1x=float(R['obs'][k, n-50:n, b5+6].mean()))
FP = {}
print('Linearisation of the ORIGINAL policy at static hold points (finite differences)')
for k in [1, 2, 3, 0, 4, 8]:
    H = HOLD[k]; q, a, e, res = fixed_point(Wn, H['tgt'], H['q'], H['a'], f1x=H['f1x'])
    x0 = static_obs(q, H['tgt'], a, H['f1x']); Jp = jac(Wn, x0); _, Jk = fk(np.r_[q, H['f1x']]); Jk = Jk[:, :6]
    FP[k] = dict(q=q, a=a, x0=x0, J=Jp, Jk=Jk, tgt=H['tgt'], f1x=H['f1x'])
    Kq = sum(Jp[:, fidx(h, 'q')[:6]] for h in range(6)); Ke = sum(Jp[:, fidx(h, 'err')] for h in range(6))
    Kqd = sum(Jp[:, fidx(h, 'qd')[:6]] for h in range(6)); Ktv = sum(Jp[:, fidx(h, 'tv')] for h in range(6))
    A = sum(Jp[:, 150+9*l:159+9*l] for l in range(10))
    Cpos = np.linalg.solve(np.eye(9) - A, Kq - 5*Ke @ Jk)[:6]; Cvel = np.linalg.solve(np.eye(9) - A, Kqd + Ktv @ Jk)[:6]
    L0 = HALF[:, None]*Cpos; Td = HALF[:, None]*Cvel
    ev = np.linalg.eigvals(L0)
    print(f'\ngoal {np.round(R["goal"][k],2)} (train k={k}), hold error {np.linalg.norm(e):.3f}')
    print('  position loop: eig of d(target)/d(q) =', np.round(ev, 2), ' diag =', np.diag(L0).round(2))
    print('  velocity gain d(target)/d(qd) [s], diag =', np.diag(Td).round(3), ' largest |entry| per row =', np.abs(Td).max(1).round(3))
    print('  action-history self gain (sum over 10 lags), diag a0..a5 =', np.diag(A)[:6].round(2), ' eig(A) max |.| =', np.abs(np.linalg.eigvals(A)).max().round(2))
    print('  direct (no action-history recursion): qd-only diag', np.diag(HALF[:, None]*Kqd[:6]).round(3), ' tipv-part diag', np.diag(HALF[:, None]*(Ktv @ Jk)[:6]).round(3))
```