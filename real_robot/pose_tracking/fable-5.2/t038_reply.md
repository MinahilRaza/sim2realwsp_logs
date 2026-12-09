HYPOTHESIS: Two causes: (1) the policy's velocity feedback (joint target shifts of up to 0.45 rad per rad/s) has a loop gain well above 1 at the oscillation frequency once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The combined edit is insensitive to the conditions I varied in the robot-side loop: doubled or extended dead time, sends every 3 or 8 steps, trajectory durations of 0.1 and 0.35 s, look-ahead of 0 and 0.35 s, a 30 ms loop, training-level and tripled observation noise, and the hold gate switched off all give 99 of 100 with no rollout oscillating. Only an implausibly large shoulder play of 0.03 rad lowers it, to 94, through hold distance and not oscillation. Velocity scale 0 and 0.1 are indistinguishable here. That the result does not depend on timing fits the linearisation: once the velocity pathway is small, the remaining position loop is a contraction, so the stability is structural and not tuned to the recorded timing. What I still lack is a credible check on the training side. Next I will replace the training joint model with a second-order response fitted to the training data (error between joint and reference driven by reference increments, which keeps unit gain at rest) and see whether the original policy then reproduces the recorded 94 of 100; if it does, I will use it to compare the original and edited policies there.

```python
# ---- training joint response: e = q - ref;  e[t+1] = a1 e[t] + a2 e[t-1] + c0 dr[t+1] + c1 dr[t]   (least squares model of the data, per joint)
ARX = np.zeros((6, 4))
for j in range(6):
    X = []; Y = []
    for k in range(100):
        n = LR[k]; q = R['arm_q'][k, :n, j].astype(float); r = R['reference_q'][k, :n, j].astype(float)
        if not (np.isfinite(q).all() and np.isfinite(r).all()) or n < 10: continue
        e = q - r; dr = np.diff(r)
        X.append(np.c_[e[1:-1], e[:-2], dr[1:], dr[:-1]]); Y.append(e[2:])
    X = np.concatenate(X); Y = np.concatenate(Y)
    ARX[j] = np.linalg.lstsq(X, Y, rcond=None)[0]
    pred = X @ ARX[j]; poles = np.roots([1, -ARX[j, 0], -ARX[j, 1]])
    print(f'{jn[j]}: a1 {ARX[j,0]:+.3f} a2 {ARX[j,1]:+.3f} c0 {ARX[j,2]:+.3f} c1 {ARX[j,3]:+.3f} | one-step R2 {1 - ((Y-pred)**2).sum()/((Y-Y.mean())**2).sum():.3f} | poles |.| {np.abs(poles).round(3)} angle {np.abs(np.angle(poles)).round(2)} rad/step')

def sim_train_batch2(Wd, TGT, Q0, AH0, F1X, steps=400, delay=2, seed=0, noise=True, gate_on=True, arx=ARX, rec_actions=False):
    rng = np.random.default_rng(seed); N = len(Q0); q = Q0.copy(); qd = np.zeros((N, 6))
    rq = Q0.copy(); rv = np.zeros((N, 6)); ah = AH0.reshape(N, 10, 9).copy(); desired = Q0.copy()
    buf = np.tile(desired[:, None, :], (1, delay + 1, 1)); gate = GateB(N); frames = None
    e1 = np.zeros((N, 6)); e2 = np.zeros((N, 6)); dr1 = np.zeros((N, 6))
    D = np.zeros((steps, N)); S = np.zeros((steps, N)); Hh = np.zeros((steps, N), bool); Aa = []
    base0 = np.tile(np.r_[np.zeros(6), [0, 0, -1.0], [0, 0, 0.52]], (N, 1))
    for t in range(steps):
        qm = q + (rng.uniform(-0.005, 0.005, (N, 6)) if noise else 0); qdm = qd + (rng.uniform(-0.05, 0.05, (N, 6)) if noise else 0)
        frame, dist_m = make_frame(qm, qdm, F1X, TGT)
        frames = np.tile(frame[:, None, :], (1, 6, 1)) if frames is None else np.concatenate([frames[:, 1:], frame[:, None, :]], 1)
        base = base0 + (np.c_[rng.normal(0, 0.05, (N, 6)), rng.normal(0, 0.02, (N, 3)), rng.uniform(-0.01, 0.01, (N, 3))] if noise else 0)
        raw = np.clip(fwd_batch(Wd, build_obs(base, frames, ah)), -3, 3)
        tip, J = fk(np.c_[q, F1X]); dist = np.linalg.norm(TGT - tip, axis=1); speed = np.linalg.norm(np.einsum('nij,nj->ni', J[:, :, :6], qd), axis=1)
        applied = gate.apply(raw, dist, np.abs(rv).max(1)) if gate_on else raw
        desired = 0.5*desired + 0.5*(CENTER + np.clip(applied[:, :6], -1, 1)*HALF)
        buf = np.concatenate([desired[:, None, :], buf[:, :-1]], 1); goal = np.clip(buf[:, delay], LO, HI)
        rq_new, rv = ref_advance(rq, rv, goal, 0.02); dr = rq_new - rq
        e_new = arx[:, 0]*e1 + arx[:, 1]*e2 + arx[:, 2]*dr + arx[:, 3]*dr1
        q_new = rq_new + e_new; qd = (q_new - q)/0.02; q = q_new; rq = rq_new; e2 = e1; e1 = e_new; dr1 = dr
        D[t], S[t], Hh[t] = dist, speed, gate.held
        if rec_actions: Aa.append(raw.astype(np.float32))
        ah = np.concatenate([ah[:, 1:], raw[:, None, :]], 1)
    return dict(dist=D, speed=S, held=Hh, a=(np.array(Aa) if rec_actions else None), ok=(D[-50:] < 0.05).all(0) & (S[-50:] < 0.20).all(0),
                dfin=D[-50:].mean(0), dmax=D[-50:].max(0), vmax=S[-50:].max(0), latched=Hh[-1], q=q)

tr = sim_train_batch2(Wn, TGT_tr, Q0_tr, AH0_tr, F1_tr, rec_actions=True)
rec_ok = R['success'].astype(bool)
print(f'\ntraining model v2, ORIGINAL policy: success {tr["ok"].sum()}/100 (recorded 94); per-rollout agreement {(tr["ok"] == rec_ok).mean():.2f}; tail speed mean {tr["speed"][-50:].mean():.3f}; '
      f'wr1 action std tail {tr["a"][-100:, :, 5].std(0).mean():.3f} (recorded ~0.021); latched {tr["latched"].sum()} (recorded 19)')
d_rec = np.array([np.linalg.norm(R['obs'][k, LR[k]-50:LR[k], b5+17:b5+20], axis=1).mean()/5 for k in range(100)])
print('final distance model vs recorded: corr %.3f, mean abs diff %.4f' % (np.corrcoef(tr['dfin'], d_rec)[0, 1], np.abs(tr['dfin'] - d_rec).mean()), '| model fails', np.where(~tr['ok'])[0])
```