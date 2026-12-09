HYPOTHESIS: Two causes: (1) the policy's velocity feedback (joint target shifts of up to 0.45 rad per rad/s) has a loop gain well above 1 at the oscillation frequency once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The combined edit behaves as intended in the pessimistic robot-side loop. With the velocity columns at 0.1 and the body routing at 0.65, 0.8 or 1.0, all four goals settle with zero residual speed in both arm variants; goals 1-3 end at 0.005-0.029 m and mostly latch the hold gate, and goal 0 ends at 0.024-0.035 m. The routing alone does not stop the oscillation, and the velocity scaling alone leaves goal 0 at 0.069-0.079 m, so each edit addresses its own cause. The internal loop added by the routing has a gain of only about +0.1 for pitch and +0.05 for roll, so it cannot run away. At velocity scale 0.25 goal 0 still oscillates with the ideal shoulder, so 0.25 has no margin and 0.1 or 0 does. These are four goals from four start states; next I will test breadth. I will build a batched version of the robot-side loop and run the candidates over all 100 training goals and start poses, in both arm variants, reporting success counts and the distribution of final distance and speed.

```python
def sim_target_batch(Wd, TGT, Q0, AH0, T_end=8.0, dead=DEAD, play=(0, 0, 0, 0, 0, 0), noise=None, seed=0, dt_send=0.0294, dt_norm=0.02, send_every=5, phase=0,
                     look=0.2, traj_D=0.2, send_off=0.008, gate_on=True, base=BASE_T, f1x=F1X_T, V0=None, REF0=None, SENT0=None, rec_actions=False):
    rng = np.random.default_rng(seed); N = len(Q0); TGT = np.asarray(TGT, float); dead = np.asarray(dead, float)*np.ones(6); play = np.asarray(play, float)
    st0 = np.zeros(6); sq0 = np.array(Q0, float); sv0 = np.zeros((N, 6)) if V0 is None else np.array(V0, float); sq1 = np.array(Q0 if SENT0 is None else SENT0, float)
    cmds = []; ptr = np.zeros(6, int); out = np.array(Q0, float); tprev = None; vout = sv0.copy()
    rq = np.array(Q0, float); rv = np.zeros((N, 6)); desired = np.array(Q0, float); goal = np.array(Q0, float)
    if REF0 is not None: rq, rv, desired, goal = [np.array(x, float).copy() for x in REF0]
    gate = GateB(N); ah = np.array(AH0, float).reshape(N, 10, 9).copy(); frames = None; t = 0.0; counter = phase
    F1 = np.full(N, f1x) if np.isscalar(f1x) else np.asarray(f1x, float); baseN = np.tile(base, (N, 1))
    Ts = []; D = []; S = []; Hh = []; Aa = []
    while t < T_end:
        for j in range(6):
            while ptr[j] < len(cmds) and cmds[ptr[j]][0] + dead[j] <= t:
                ts, tg = cmds[ptr[j]]; ta = ts + dead[j]
                qa, va = hermite(sq0[:, j], sv0[:, j], sq1[:, j], traj_D, ta - st0[j])
                st0[j] = ta; sq0[:, j] = qa; sv0[:, j] = va; sq1[:, j] = tg[:, j]; ptr[j] += 1
        qp, vp = hermite(sq0, sv0, sq1, traj_D, t - st0[None, :])
        new = np.clip(out, qp - play, qp + play)
        if tprev is not None: vout = np.where(play > 0, (new - out)/(t - tprev), vp)
        out = new; tprev = t; q, qd = out, vout
        qm = q + (rng.uniform(-noise[0], noise[0], (N, 6)) if noise else 0); qdm = qd + (rng.uniform(-noise[1], noise[1], (N, 6)) if noise else 0)
        frame, dist_m = make_frame(qm, qdm, F1, TGT)
        frames = np.tile(frame[:, None, :], (1, 6, 1)) if frames is None else np.concatenate([frames[:, 1:], frame[:, None, :]], 1)
        raw = np.clip(fwd_batch(Wd, build_obs(baseN, frames, ah)), -3, 3)
        tip, J = fk(np.c_[q, F1]); dist = np.linalg.norm(TGT - tip, axis=1); speed = np.linalg.norm(np.einsum('nij,nj->ni', J[:, :, :6], qd), axis=1)
        applied = gate.apply(raw, dist_m, np.abs(rv).max(1)) if gate_on else raw
        desired = 0.5*desired + 0.5*(CENTER + np.clip(applied[:, :6], -1, 1)*HALF); goal = np.clip(desired, LO, HI)
        rq, rv = ref_advance(rq, rv, goal, 0.02); counter += 1; sent = False
        if counter % send_every == 0:
            cmds.append((t + send_off, ref_advance(rq.copy(), rv.copy(), goal, look)[0] if look > 0 else rq.copy())); sent = True
        Ts.append(t); D.append(dist); S.append(speed); Hh.append(gate.held.copy())
        if rec_actions: Aa.append(raw.astype(np.float32))
        ah = np.concatenate([ah[:, 1:], raw[:, None, :]], 1); t += dt_send if sent else dt_norm
    Ts = np.array(Ts); D = np.array(D); S = np.array(S); Hh = np.array(Hh); m = Ts >= Ts[-1] - 1.0
    return dict(t=Ts, dist=D, speed=S, held=Hh, a=(np.array(Aa) if rec_actions else None), q=q.copy(), last_a=raw.copy(),
                ok=(D[m] < 0.05).all(0) & (S[m] < 0.20).all(0), dfin=D[m].mean(0), dmax=D[m].max(0), vmax=S[m].max(0), latched=Hh[-1])

def report(name, r, extra=''):
    print(f'{name:26s}{extra} success {r["ok"].sum():3d}/{len(r["ok"])} | final dist p50 {np.median(r["dfin"]):.3f} p90 {np.percentile(r["dfin"], 90):.3f} | '
          f'still oscillating (vmax>0.2) {(r["vmax"] > 0.2).sum():3d} | dist>0.05 {(r["dmax"] > 0.05).sum():3d} | latched {r["latched"].sum():3d}')

t0 = time.time()
chk = sim_target_batch(Wn, TGT_tr[:4], Q0_tr[:4], AH0_tr[:4]); print('timing for 4 rollouts %.1f s' % (time.time() - t0))
CANDS = [('original', Wn), ('vel x0.1', scale_cols(Wn, VEL_COLS, 0.1)), ('vel x0.1 + route 0.8', edit_combo(Wn, 0.1, 0.8)),
         ('vel x0 + route 0.8', edit_combo(Wn, 0.0, 0.8)), ('vel x0.25 + route 0.8', edit_combo(Wn, 0.25, 0.8))]
print('Robot-side loop (pessimistic), 100 training goals from their recorded start poses (arm at rest), 8 s')
RES = {}
for name, Wv in CANDS:
    for pname, play in [(' ideal', (0,)*6), (' play ', (0, 0.012, 0, 0, 0, 0))]:
        r = sim_target_batch(Wv, TGT_tr, Q0_tr, AH0_tr, play=play); RES[(name, pname)] = r; report(name, r, pname)
print('total time %.0f s' % (time.time() - t0))
```