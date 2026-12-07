HYPOTHESIS: The policy times its lateral approach and advance for the fast training gripper; in the target the fingers open three times slower (0.05 m/s cap) and are weak, so finger 0 gets pinned beside the handle or butts on its face while the policy, reading finger 1 as open, keeps pushing, and later under-commands the pull.

The input-shift test rules out the combined response: the policy's position servo reads mostly its joint angles, and shifting the handle reading by 10 mm changes the along-handle command by only about 2 mm/step, so cancelling the -22 drift would need an absurd 50 mm fictitious shift. That leaves a real design problem. The closed-gripper reaction always sweeps sideways and toward the handle base while it backs off, and in the target a freed finger still needs up to 14 steps to open, so the reaction lasts long enough for those drifts to matter. A single linear unit cannot tell "stuck" from "free but slow" without a velocity term, which I showed misfires. Before deciding between the strong 4 cm setting, the gentler 2.5 cm setting and no detector at all, I want a rough quantitative picture of the excursion. I will step the recorded jam states forward for about 40 steps with a data-fitted free-space model only (first-order joint tracking plus the linearised gripper-frame map, with the finger released once the push is removed and then opening at the measured 2.5 mm/step). It has no contact physics, so it is a kinematic extrapolation of the data and not a simulator of the environment, and I will treat it as a rough guide. I will report where the gripper is when the lag clears and when it returns to contact depth, compared with the entry window (sideways -8 to +12 mm, along-handle above -8 mm).

```python
ALPHA = ft_tg[:, 0].astype(float); BETA_ = ft_tg[:, 1].astype(float)
# check obs scaling of joint_vel vs per-step joint change
dq_chk = Otg[:, 21:31, 14:21] - Otg[:, 20:30, 14:21]
print('joint_vel obs / (dq per step): median ratio', np.median((Otg[:, 21:31, 35:42] / (dq_chk + 1e-9))[np.abs(dq_chk) > 2e-3]))
def surrogate(o0, dq0, Wd, T=45, release_retreat=0.002, frictional=False):
    o = o0.copy(); dq = dq0.copy(); released = False; x0 = h_local(o[None], SLQ)[0, 0]
    traj = []; npush_free = 0
    for t in range(T):
        a = np.clip(policy_forward(Wd, o[None])[5][0], -1, 1)
        cmd = local_disp(a)
        hl = h_local(o[None], SLQ)[0]
        lag_ = -(o[60] + o[61])
        traj.append((t, 1000 * hl[0], 1000 * hl[1], 1000 * hl[2], o[60], o[61], cmd[0], cmd[1], cmd[2], a[7], released))
        # release logic
        if not released:
            if frictional:
                npush_free = npush_free + 1 if cmd[0] > -8 else 0
                if npush_free >= 2: released = True
            if hl[0] - x0 >= release_retreat: released = True
        blocked = (not released) and (cmd[0] < 0)
        dq_new = ALPHA * dq + BETA_ * 0.05 * a[:7]
        if blocked:
            dq_new = np.zeros(7)
        elif not released:
            # still in contact: allow only the depth retreat component (lateral motion held by the contact)
            dhl = dq_new @ J; dhl[1] = 0.0; dhl[2] = 0.0; dq_new = dhl @ Jp
        dhl = dq_new @ J
        R = quat_to_R(o[SLQ]); deef = -R @ dhl
        q = o[14:21] + dq_new
        o[14:21] = q; o[21:28] = np.cos(q); o[28:35] = np.sin(q); o[35:42] = dq_new / 0.05
        o[42:49] = (dq_new - dq) / 0.05 ** 2 * 0.0
        o[49:52] += deef; o[10:13] -= deef; o[7:10] -= deef
        dq = dq_new
        # fingers
        v0 = 0.0; v1 = 0.0
        if a[7] < 0:
            if o[61] > -0.0395: o[61] = max(o[61] - 0.0025, -0.0395); v1 = -0.05
            if released and o[60] < 0.0398: o[60] = min(o[60] + 0.0025, 0.0398); v0 = 0.05
        o[62] = v0; o[63] = v1
    return traj
def summarize(traj, label):
    tr_ = np.array([r[:10] for r in traj], dtype=float)
    lag_ = -(tr_[:, 4] + tr_[:, 5]) * 1000
    clear = np.where(lag_ < 3.5)[0]
    xmax = tr_[:, 1].max(); imax = tr_[:, 1].argmax()
    s = '%-26s max depth %5.1f mm at step %2d (y %+6.1f z %+6.1f)' % (label, xmax, imax, tr_[imax, 2], tr_[imax, 3])
    if len(clear):
        c = clear[0]
        s += ' | lag clear at step %2d: hl [%5.1f %+6.1f %+6.1f]' % (c, tr_[c, 1], tr_[c, 2], tr_[c, 3])
        back = np.where((tr_[:, 1] < 33.5) & (np.arange(len(tr_)) > c))[0]
        if len(back): s += ' | back at contact depth step %2d: y %+6.1f z %+6.1f' % (back[0], tr_[back[0], 2], tr_[back[0], 3])
        else: s += ' | not back at contact depth within horizon; final hl [%5.1f %+6.1f %+6.1f]' % (tr_[-1, 1], tr_[-1, 2], tr_[-1, 3])
    else:
        s += ' | lag never clears; final f0 %.3f hl [%5.1f %+6.1f %+6.1f]' % (tr_[-1, 4], tr_[-1, 1], tr_[-1, 2], tr_[-1, 3])
    print(s)
WG = {k: np.load('/work/best_1/%s.npy' % k) if os.path.exists('/work/best_1/%s.npy' % k) else np.asarray(load_original(k)) for k in NAMES}
cases = [('tg5', 5, 47, True), ('tg14', 14, 52, True), ('tg6', 6, 43, True), ('tg16', 16, 40, True), ('tg7', 7, 34, False), ('tg9', 9, 33, False)]
for nm_, e, t0, fr in cases:
    o0 = Otg[e, t0].astype(float); dq0 = (Otg[e, t0, 14:21] - Otg[e, t0 - 1, 14:21]).astype(float)
    print('\n%s start t=%d hl(mm) %s f0 %.3f f1 %.3f' % (nm_, t0, (1000 * h_local(o0[None], SLQ)[0]).round(1), o0[60], o0[61]))
    for lab, Wd in [('reread-only', WRE_), ('2.5cm (best_1)', WG), ('4cm (saved)', Wnew)]:
        summarize(surrogate(o0, dq0, Wd, T=60, frictional=fr), lab)
```