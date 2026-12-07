HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the handle is driven by joint 1's push and friction-locks once that command falls below about 0.45, which the policy's posture-based schedule does at q1 of 0.85-0.9, before the handle reaches the 1.2 rad that releases the latch, and joint 0's pull on the still-latched door works against the turn.

I now have the edit builder (`make_edit4`, row scales plus velocity-reading scales) and the delayed-loop stability summary (`mode_table`) with their exact behaviour, so I can evaluate revised candidates consistently with the earlier work.

One open item from the attribution is the gripper: about half of the decline in joint 1's command was carried by the second finger's position and velocity, and the fingers spread from about 0.036/-0.026 m to fully open (0.040/-0.035 m) as the arm over-travels. I need to know whether that opening is commanded by the policy or forced by the handle, and how the gripper responds to its command, because it decides whether the gripper is part of the cause or just a symptom.

I will tabulate the gripper command and finger positions by phase in training and target, and test how finger speed depends on the delayed command: on its sign only, or on its magnitude. If the fingers open only after the gripper command turns negative, and the training episodes show the same opening once the door swings, the finger signal is the policy's own "door is opening" cue. That would mean the back-off is the policy acting as if the door had already opened.

```python
def phase_table(D, eps, name):
    print(f"\n{name}: gripper by phase (mean over steps): a7 pre-clip mean / frac(a7>0) / finger1 / finger2 / finger gap")
    O_ = D['obs'][eps]; A_ = D['actions'][eps]
    h_ = O_[..., 13]; hg_ = O_[..., 6]; d_ = np.linalg.norm(O_[..., 10:13], axis=-1)
    masks = {'approach (handle<0.03, d>0.03)': (h_ < 0.03) & (d_ > 0.03), 'turn 0.1-0.6': (h_ > 0.1) & (h_ < 0.6) & (hg_ < 0.1),
             'turn 0.6-1.0': (h_ >= 0.6) & (h_ < 1.0) & (hg_ < 0.1), 'turn 1.0-1.2': (h_ >= 1.0) & (h_ < 1.2) & (hg_ < 0.1),
             'opening (hinge 0.1-0.3)': (hg_ >= 0.1) & (hg_ < 0.3), 'open (hinge>0.3)': hg_ >= 0.3}
    for k_, m_ in masks.items():
        if m_.sum() == 0: print(f"  {k_:32s} --"); continue
        a7 = A_[..., 7][m_]
        print(f"  {k_:32s} n={m_.sum():6d}  a7 {a7.mean():+.3f}  frac>0 {np.mean(a7 > 0):.2f}  f1 {O_[..., 60][m_].mean():.4f}  f2 {O_[..., 61][m_].mean():+.4f}  gap {(O_[..., 60] - O_[..., 61])[m_].mean():.4f}")

phase_table(tr, list(range(100)), "TRAINING (100 episodes)")
phase_table(tg, succ_list, "TARGET successes")
phase_table(tg, fail_specific, "TARGET target-specific failures")

# stalled part of the failures, by time
print("\nTARGET failures: time course after q1 passes 0.75 (mean over the 7): steps since, q1, a7 (recorded), finger1, finger2, a1 recorded")
for dt_ in [0, 10, 20, 30, 40, 60, 80, 120, 200]:
    vals = []
    for e in fail_specific:
        o = obs_t[e]; t0 = cross(o[:, 15], 0.75); t = min(t0 + dt_, 499)
        vals.append([o[t, 15], act_t[e, max(t - 4, 0):t + 5, 7].mean(), o[t, 60], o[t, 61], np.clip(act_t[e, max(t - 4, 0):t + 5, 1], -1, 1).mean(), o[t, 13]])
    v_ = np.mean(vals, 0)
    print(f"  +{dt_:3d}: q1 {v_[0]:.3f}  a7 {v_[1]:+.3f}  f1 {v_[2]:.4f}  f2 {v_[3]:+.4f}  a1 {v_[4]:+.3f}  handle {v_[5]:.3f}")

# how do the fingers respond to the command?  finger gap rate vs delayed a7 (sign vs magnitude), target data
X_, Y_ = [], []
for e in range(20):
    o = obs_t[e]; a7 = act_t[e, :, 7]; gap = o[:, 60] - o[:, 61]
    for t in range(5, 498):
        X_.append(a7[t - 2]); Y_.append(gap[t + 1] - gap[t])
X_, Y_ = np.array(X_), np.array(Y_)
print("\nfinger gap change per step vs command 2 steps earlier (target):")
for lo_, hi_ in [(-1.01, -0.5), (-0.5, -0.2), (-0.2, -0.05), (-0.05, 0), (0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.01)]:
    m_ = (X_ > lo_) & (X_ <= hi_)
    if m_.sum(): print(f"  a7 in ({lo_:+.2f},{hi_:+.2f}]  n={m_.sum():5d}  mean gap change {Y_[m_].mean()*1000:+.3f} mm/step  median {np.median(Y_[m_])*1000:+.3f}")
```