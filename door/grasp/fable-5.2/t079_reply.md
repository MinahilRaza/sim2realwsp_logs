HYPOTHESIS: The policy relies on finger force to finish opening while its fingertip is already touching the handle; the target gripper is too weak for that, so finger 0 stalls under the arm's forward push while the policy, reading finger 1 as open, keeps pushing, and later it under-commands the pull because the hold reading looks like an empty gripper.

The stall-pattern grid shows the response generalises across door placements. On entry states from 88 training episodes, with finger 0 anywhere from 12 to 33 mm open and finger 1 open, the relay is fully on and the depth command is +31 to +34 mm/step in every episode (minimum +24), and the relief's effect is purely in depth (sideways -1 to +2, along-handle -5 to +3). It switches off between 35 and 37 mm of finger-0 opening, which matches the opening needed for the handle to enter, and it stays off when finger 0 is pinned below about 1 cm. I considered two refinements, a finger-velocity veto and a depth limit on the back-off, which the relay's logic would now allow; I am leaving them out because each adds another repurposed unit and a threshold for a modest gain, and the plain version has the fewest assumptions. One situation is still unexamined: after a pinned finger releases on its own and starts opening, the relief becomes active for the roughly ten steps until it catches up. I will extrapolate that phase for target episodes 7 and 9 (rough free-space model again) and compare with what actually happened in the recordings, to see whether the extra back-off keeps the gripper in enterable cells.

```python
def surrogate_free(o0, dq0, Wd, T=45):
    # finger already free: opens at the cap whenever commanded open; no contact at all
    o = o0.copy(); dq = dq0.copy(); traj = []
    for t in range(T):
        a = np.clip(policy_forward(Wd, o[None])[5][0], -1, 1)
        cmd = local_disp(a); hl = h_local(o[None], SLQ)[0]
        traj.append((t, 1000 * hl[0], 1000 * hl[1], 1000 * hl[2], o[60], o[61], cmd[0], cmd[1], cmd[2], a[7], True))
        dq_new = ALPHA * dq + BETA_ * 0.05 * a[:7]
        dhl = dq_new @ J; R = quat_to_R(o[SLQ]); deef = -R @ dhl
        q = o[14:21] + dq_new
        o[14:21] = q; o[21:28] = np.cos(q); o[28:35] = np.sin(q); o[35:42] = dq_new / 0.05; o[42:49] = 0.0
        o[49:52] += deef; o[10:13] -= deef; o[7:10] -= deef
        dq = dq_new
        v0 = v1 = 0.0
        if a[7] < 0:
            if o[61] > -0.0395: o[61] = max(o[61] - 0.0025, -0.0395); v1 = -0.05
            if o[60] < 0.0398: o[60] = min(o[60] + 0.0025, 0.0398); v0 = 0.05
        o[62] = v0; o[63] = v1
    return traj
for nm_, e, t0 in [('tg7 post-release', 7, 88), ('tg9 post-release', 9, 342), ('tg16 from onset', 16, 38)]:
    o0 = Otg[e, t0].astype(float); dq0 = (Otg[e, t0, 14:21] - Otg[e, t0 - 1, 14:21]).astype(float)
    print('\n%s start t=%d hl(mm) %s f0 %.4f f1 %.4f | recorded: hl 8 steps later %s, 16 steps later %s' % (nm_, t0, (1000 * h_local(o0[None], SLQ)[0]).round(1), o0[60], o0[61], (1000 * HLg[e, t0 + 8]).round(1), (1000 * HLg[e, t0 + 16]).round(1)))
    for lab, Wd in [('original', WORIG_), ('reread-only', WRE_), ('saved edit', Wsaved)]:
        trj = surrogate_free(o0, dq0, Wd, T=50) if 'post' in nm_ else surrogate(o0, dq0, Wd, T=60, frictional=True)
        tr_ = np.array([r[:10] for r in trj], dtype=float)
        ent = np.where(tr_[:, 1] < 25)[0]
        xmax = tr_[:, 1].max(); imax = int(tr_[:, 1].argmax())
        print('   %-12s max depth %5.1f at step %2d (y %+5.1f z %+5.1f) | %s' % (lab, xmax, imax, tr_[imax, 2], tr_[imax, 3], ('reaches entry depth (25 mm) at step %d with y %+5.1f z %+5.1f f0 %.3f' % (ent[0], tr_[ent[0], 2], tr_[ent[0], 3], tr_[ent[0], 4])) if len(ent) else 'does not reach entry depth; final hl [%.0f %+.0f %+.0f] f0 %.3f' % (tr_[-1, 1], tr_[-1, 2], tr_[-1, 3], tr_[-1, 4])))
```