HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower, narrower); the policy's grasp is a timed, velocity-driven sequence (align → close → lift) started by horizontal alignment, with the hand height at that moment (about 0.95 m, suited to the tall carton) never corrected for the carton's height, so on the short carton the fingers meet the gable or nothing.

The lift decision is also velocity-driven: patching joint_vel alone flips the joint-1 and joint-3 actions by about ±2, while all position inputs contribute under 0.03. So after alignment the policy runs a learned macro whose timing is intrinsic. However, training episode 9 (closing too high, reopening, closing again lower) suggests the macro is height-sensitive at particular moments. I will now test the height sensitivity inside the macro, step by step after the first close command (pre-contact only), with consistent vertical displacements and with relative z alone, to see whether there is a moment at which height decides between "keep closing" and "reopen and descend", and how strong that gate is.

```python
def macro_states(obs, act, fc, off):
    X = []
    for e in range(obs.shape[0]):
        r = contact_stats(obs, act, e)
        tc = int(r[0]) if r is not None else 500
        t = fc[e] + off
        if 5 < t < tc - 1:
            X.append(obs[e, t])
    return np.array(X)
print('TRAIN: per offset after first close (pre-contact states only): base grip raw; effect of consistent vertical displacement dz and of rel_z-only shift')
for off in range(-2, 9):
    X = macro_states(obs_tr, act_tr, fc_tr, off)
    if len(X) < 8: continue
    b = raw_out(W, X)
    line = f' off {off:+d} n {len(X):3d} q0 {X[:, 60].mean():.3f} relz {X[:, 2].mean():.3f} | base grip {b[:, 7].mean():+.2f} close {(b[:, 7] > 0).mean():.2f} a1 {np.clip(b[:, 1], -1, 1).mean():+.2f} |'
    for dz in [-0.04, -0.02, 0.02, 0.04]:
        X2, _, _ = displace(X, np.array([0, 0, dz])); o2 = raw_out(W, X2.astype(np.float32))
        line += f' dz{dz:+.2f}: {o2[:, 7].mean():+.2f}/{(o2[:, 7] > 0).mean():.2f}/a1 {np.clip(o2[:, 1], -1, 1).mean():+.2f}'
    for dr in [0.02, 0.04]:
        X3 = X.copy(); X3[:, 2] += dr; o3 = raw_out(W, X3)
        line += f' | relz{dr:+.2f}: {o3[:, 7].mean():+.2f}/{(o3[:, 7] > 0).mean():.2f}'
    print(line)
print('TARGET:')
for off in range(-2, 12):
    X = macro_states(obs_tg, act_tg, fc_tg, off)
    if len(X) < 5: continue
    b = raw_out(W, X)
    line = f' off {off:+d} n {len(X):3d} q0 {X[:, 60].mean():.3f} relz {X[:, 2].mean():.3f} | base grip {b[:, 7].mean():+.2f} close {(b[:, 7] > 0).mean():.2f} a1 {np.clip(b[:, 1], -1, 1).mean():+.2f} |'
    for dz in [-0.04, -0.02, 0.02, 0.04]:
        X2, _, _ = displace(X, np.array([0, 0, dz])); o2 = raw_out(W, X2.astype(np.float32))
        line += f' dz{dz:+.2f}: {o2[:, 7].mean():+.2f}/{(o2[:, 7] > 0).mean():.2f}/a1 {np.clip(o2[:, 1], -1, 1).mean():+.2f}'
    print(line)
```