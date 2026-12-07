HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50, so unsaturated joint commands deliver 60% of their training force and the handle stalls near 1.09 rad for door rotations at one end of the range; the delay additionally leaves the policy's velocity-type feedback loops marginal (period about 9 steps), so restoring force with a plain output gain would destabilise them.

The candidate comparison is sobering and useful. Output gain alone raises the velocity-type root from 0.94/0.96 (approach/turn) to 1.08/1.10 and makes it unstable in 82-96% of states, so a plain 50/30 rescale is predicted to trade the stall for strong oscillation. Reducing the velocity reading helps (0.94/1.01 at 0.48) but does not get back to the recorded level in the turn phase, because the position and acceleration feedback also scale with the output gain. The position look-ahead does what theory says for the position-type mode (0.86-0.90 down to 0.78) but worsens the velocity-type mode (1.00/1.02), since its velocity term passes through the same delayed path; with output gain it is the worst option (1.17/1.20). So anticipation by velocity extrapolation is not a good fix here, and I will report it as the rejected alternative. To find a more targeted way to add force, I will look at which joints make up the least-damped velocity-type mode. If it is dominated by the unloaded wrist joints 4 and 6 (which have the highest velocity and position gains but carry almost no sustained command), then the force compensation can be applied to the loaded joints without feeding that mode.

```python
def mode_participation(Wd, S, PL, delay):
    part = []; mags = []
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
        u = a if delay == 0 else blk(4)
        rows = [q_ + C * v_ + E * u, A * v_ + B * u, q_, u]
        for i in range(delay):
            rows.append(blk(5 + i) if i < delay - 1 else a)
        ev, vec = np.linalg.eig(np.concatenate(rows))
        per = 2 * np.pi / np.maximum(np.abs(np.angle(ev)), 1e-9); m = (per >= 3) & (per < 12)
        if not m.any(): continue
        k = np.where(m)[0][np.argmax(np.abs(ev[m]))]
        vv = np.abs(vec[7:14, k]); part.append(vv / vv.sum()); mags.append(abs(ev[k]))
    return np.array(part).mean(0), np.mean(mags)

for name, kw in (('original', dict()), ('s=5/3', dict(s=5 / 3))):
    Wd = make_edit(**kw)
    for lab, S in (('approach', S_app_tg), ('turn', S_turn_tg)):
        p, m = mode_participation(Wd, S, PL_TG, 2)
        print(f'{name:9s} {lab:8s} least-damped velocity-type mode: mean |root| {m:.2f}; joint participation (velocity components) {p.round(2)}')

# per-joint feedback gains of the original policy (turn states, target): diagonal velocity, acceleration and total position gains
Kq_l, Kv_l, Ka_l, sat_l = [], [], [], []
for o in S_turn_tg:
    a0, Kq, Kv, Ka = policy_gains(W, o); Kq_l.append(np.diag(Kq)); Kv_l.append(np.diag(Kv)); Ka_l.append(np.diag(Ka)); sat_l.append(np.abs(a0[:7]) >= 1)
print('turn states (target): diag d a_j/d v_j', np.mean(Kv_l, 0).round(1), '\n   diag d a_j/d acc_j', np.mean(Ka_l, 0).round(2), '\n   diag total d a_j/d q_j', np.mean(Kq_l, 0).round(1), '\n   fraction saturated', np.mean(sat_l, 0).round(2))
m = turn_mask(tg, 20)
print('mean clipped command in target turn phase', tg['actions'][:20][m][:, :7].mean(0).round(2))
m2 = (np.abs(tg['obs'][:, :, 13]) > 1.0) & (tg['obs'][:, :, 6] < 0.1)
print('mean clipped command in target, handle > 1.0 and door not yet open', tg['actions'][m2][:, :7].mean(0).round(2))
m3 = tg['obs'][:, :, 6] > 0.1
print('mean clipped command in target while door swings open (hinge>0.1)', tg['actions'][m3][:, :7].mean(0).round(2))
m4 = tr['obs'][:, :, 6] > 0.1
print('mean clipped command in train  while door swings open (hinge>0.1)', tr['actions'][m4][:, :7].mean(0).round(2))
```