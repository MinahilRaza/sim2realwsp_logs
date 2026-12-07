HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50; with only 60% of the training force on the unsaturated load-carrying joints the gripper slides along the handle instead of pushing it, the posture reaches the end of the policy's posture schedule while the handle is still near 1.09 rad, and it ends in a friction-locked stall; the delay additionally leaves the wrist velocity loops (joints 4 and 6) marginal.

Reducing only the two wrist velocity readings is clearly the more surgical delay accommodation. With the load-joint gain it brings the velocity-type root to 0.94/0.89 with 12% of states unstable in both phases, equal to or better than the recorded target (0.94/0.96, 12% and 28%), and on its own it gives 0.86/0.89. Its side effect on mean commands is negligible in the turn, pull and hold phases (shifts of 0.02 or less) and small in the reach (0.11 at most on a4), whereas scaling all seven velocity readings shifts turn-phase commands by up to 0.28. What remains is the position-type mode, which the output gain makes somewhat worse (unstable in 14-21% of states against 0-7%). The look-ahead helped exactly that mode earlier but hurt the velocity-type mode, and I now suspect that was because it added a large velocity term on joint 6, whose position gain is -55 per rad. So I will test a look-ahead restricted to the five positioning joints (0, 1, 2, 3, 5), where the 0.1 s of delay corresponds to a real displacement, and check which joints carry the position-type mode.

```python
def make_edit4(rows_scale=None, vel_scale=None, tau=0.0, tau_joints=(0, 1, 2, 3, 5)):
    Wd = {n: load_original(n).copy() for n in NAMES}
    W0o = load_original('W0')
    if tau != 0.0:
        for j in tau_joints:                       # channel k reads obs_k + tau * d(obs_k)/d(q_j) * v_j  (validated kinematics at the reference posture)
            col = (W0o / sig[None, :]) @ G_ref[:, j]
            Wd['W0'][:, VEL[j]] += tau * col * sig[VEL[j]]
            Wd['b0'] += tau * col * muv[VEL[j]]
    if vel_scale:
        for j, g in vel_scale.items():
            direct = W0o[:, VEL[j]]
            Wd['W0'][:, VEL[j]] += (g - 1.0) * direct
            Wd['b0'] += (g - 1.0) * direct * muv[VEL[j]] / sig[VEL[j]]
    if rows_scale:
        for r, sc in rows_scale.items():
            Wd['W2'][r] *= sc; Wd['b2'][r] *= sc
    return Wd
WR = {4: 0.6, 6: 0.6}
variants = [('original', make_edit4()),
            ('P1 + wrist vel x0.6', make_edit4(LOADED, WR)),
            ('P1 + wrist x0.6 + lookahead 0.05 (j0-3,5)', make_edit4(LOADED, WR, tau=0.05)),
            ('P1 + wrist x0.6 + lookahead 0.10 (j0-3,5)', make_edit4(LOADED, WR, tau=0.10)),
            ('lookahead 0.10 (j0-3,5) + wrist x0.6, no gain', make_edit4(None, WR, tau=0.10)),
            ('lookahead 0.10 (j0-3,5) only', make_edit4(None, None, tau=0.10))]
print('TARGET plant, delay 2 (linearised free-arm loop)')
for name, Wd in variants:
    print(f'{name:46s} approach:', mode_table(Wd, S_app_tg, PL_TG, 2))
    print(f'{"":46s} turn    :', mode_table(Wd, S_turn_tg, PL_TG, 2))

# which joints carry the least-damped position-type mode for P1 + wrist?
def pos_mode_participation(Wd, S, PL, delay):
    part = []
    for o in S:
        a0, Kq, Kv, Ka = policy_gains(Wd, o)
        unsat = (np.abs(a0[:7]) < 1.0).astype(float)[:, None]
        Kq2, Kv2, Ka2 = Kq * unsat, Kv * unsat, Ka * unsat
        A, B, C, E, kp, kd = PL['A'], PL['B'], PL['C'], PL['E'], PL['kp'], PL['kd']
        nb = 4 + delay; n = 7 * nb; I = np.eye(7)
        def blk(i):
            M = np.zeros((7, n)); M[:, 7 * i:7 * i + 7] = I; return M
        q_, v_, qp_, up_ = blk(0), blk(1), blk(2), blk(3)
        acc = kp * (0.05 * up_ - (q_ - qp_)) - kd * v_
        a = Kq2 @ q_ + Kv2 @ v_ + Ka2 @ acc
        u = blk(4)
        rows = [q_ + C * v_ + E * u, A * v_ + B * u, q_, u, blk(5), a]
        ev, vec = np.linalg.eig(np.concatenate(rows))
        per = 2 * np.pi / np.maximum(np.abs(np.angle(ev)), 1e-9); m = (per >= 12) & (per < 40)
        if not m.any(): continue
        k = np.where(m)[0][np.argmax(np.abs(ev[m]))]
        if abs(ev[k]) < 0.97: continue
        vv = np.abs(vec[0:7, k]); part.append(vv / vv.sum())
    return np.array(part).mean(0), len(part)
for name, Wd in variants[:2]:
    for lab, S in (('approach', S_app_tg), ('turn', S_turn_tg)):
        p, n = pos_mode_participation(Wd, S, PL_TG, 2)
        print(f'{name:22s} {lab:8s}: states with position-type root > 0.97: {n:3d}; joint participation (position components) {p.round(2)}')
```