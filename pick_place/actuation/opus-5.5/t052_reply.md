HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step (instantaneous gain ratio 0.45–0.55 on every joint; steady-state speed ratio ~0.72). The policy's joint_vel-driven feedback and "still travelling → keep open" cue are miscalibrated, so it closes the gripper while the hand is still above the carton.

The per-joint step maps show the change is uniform across joints. The immediate velocity response per action is ×0.45–0.55, the steady-state velocity under a sustained action is ×0.69–0.74, and velocity persists longer (0.56–0.64 vs 0.40–0.52 per step). Empirical |vel| while saturated is ×0.7 (joint 2 is an outlier at 0.39 but barely saturated). So a single global scale on joint_vel is physically justified. The right value lies between 1.4 (steady-state speed) and 1.9 (per-step response), and the probe favours the upper part. Before committing I need to know where V changes behaviour beyond the approach. I will apply vel ×1.4, ×1.7 and ×1.9 open-loop to all recorded target and train observations. For each phase segment (far approach, near/closing, grasped-not-lifted, lifted/carry, after release) I will measure the change in arm actions and how often the gripper command's sign flips. A good recalibration should mainly change the approach and closing segments and leave grasp-hold and carry largely intact (no new releases while held). Big sign flips during grasp/carry would refute it as a safe whole-policy fix.

```python
def seg_labels(obs, ph):
    E_ = obs.shape[0]; L = np.zeros((E_, 500), int)
    for e in range(E_):
        d_ = np.linalg.norm(obs[e, :, 49:52] - obs[e, :, 7:10], axis=1)
        gs = ph[e, :, 1]; g0 = np.argmax(gs) if gs.any() else 500
        lift_any = np.cumsum(ph[e, :, 2]) > 0
        rel_ = np.cumsum((~gs) & lift_any) > 0  # after grasp lost post-lift
        for t in range(500):
            if t < g0: L[e, t] = 0 if d_[t] > 0.12 else 1
            elif gs[t] and not ph[e, t, 2] and not lift_any[t]: L[e, t] = 2
            elif gs[t] and lift_any[t]: L[e, t] = 3
            elif rel_[t]: L[e, t] = 4
            else: L[e, t] = 5
    return L
segn = ['far', 'near/close', 'grasp-nolift', 'held-lift/carry', 'after-release', 'other']
Lg = seg_labels(obs_tg, ph_tg); Lr = seg_labels(obs_tr, ph_tr)
def phase_change(Wd, obs, L):
    X_ = obs.reshape(-1, 64); L_ = L.reshape(-1)
    a0 = policy_act(W, X_); a1 = policy_act(Wd, X_)
    res_ = []
    for s_ in range(6):
        m = L_ == s_
        if m.sum() == 0: res_.append((s_, 0)); continue
        da_ = np.abs(a1[m, :7] - a0[m, :7]).mean()
        flip = np.mean(np.sign(a1[m, 7]) != np.sign(a0[m, 7]))
        to_open = np.mean((a0[m, 7] > 0) & (a1[m, 7] <= 0)); to_close = np.mean((a0[m, 7] <= 0) & (a1[m, 7] > 0))
        res_.append('%s n=%d d|a|=%.3f flip=%.3f (->open %.3f ->close %.3f)' % (segn[s_], m.sum(), da_, flip, to_open, to_close))
    return res_
for sv_ in [1.4, 1.7, 1.9]:
    Wd_ = make_edit({'joint_vel': sv_})
    print('=== vel x%.1f  TARGET' % sv_); [print('  ', r_) for r_ in phase_change(Wd_, obs_tg, Lg)]
    print('=== vel x%.1f  TRAIN' % sv_); [print('  ', r_) for r_ in phase_change(Wd_, obs_tr, Lr)]
```