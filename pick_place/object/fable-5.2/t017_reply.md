HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower, narrower); the policy's approach ends with the hand aligned horizontally with the carton at a height suited to the tall carton and its close command ramps up with horizontal alignment and its own motion state, with only a weak dependence on the height above the carton, so the fingers meet the short carton at its top.

The action sequences show a slow ramp: as the hand approaches (relative x going from 0 to -0.04, relative z from 0.09 to 0.055) the joint-5 action falls from +2.5 to 0 and the gripper output rises from -1.1 to 0, and then velocity feedback makes the switch abrupt. Episode 9 shows the policy closing early at hand z 0.974 (relative z 0.08), reopening at relative z 0.061 and closing again at relative z 0.05 — so there is a height-dependent gate, but it only shows once the hand is aligned. I will now measure this gate properly: take pre-contact states where the hand is horizontally aligned with the carton, displace the hand vertically with all inputs consistent, and also vary each height-carrying input alone (relative z, carton z, hand z, joint angles) to see which input carries the gate and how strong it is.

```python
def aligned_states(obs, act, maxn=None):
    X = []
    for e in range(obs.shape[0]):
        r = contact_stats(obs, act, e)
        tc = int(r[0]) if r is not None else 200
        for t in range(20, tc - 1):
            o = obs[e, t]
            if abs(o[0] + 0.035) < 0.015 and abs(o[1]) < 0.02 and o[2] < 0.11:
                X.append(o)
    return np.array(X)
Atr = aligned_states(obs_tr, act_tr); Atg = aligned_states(obs_tg, act_tg)
print('aligned pre-contact states: train', len(Atr), 'target', len(Atg))
print('train aligned: relz mean', Atr[:, 2].mean().round(3), 'eefz-milkz', (Atr[:, 51] - Atr[:, 9]).mean().round(3), 'q0', Atr[:, 60].mean().round(3), 'grip raw', raw_out(W, Atr)[:, 7].mean().round(2))
print('target aligned: relz mean', Atg[:, 2].mean().round(3), 'eefz-milkz', (Atg[:, 51] - Atg[:, 9]).mean().round(3), 'q0', Atg[:, 60].mean().round(3), 'grip raw', raw_out(W, Atg)[:, 7].mean().round(2))
def profile_by_height(Wt, X, heights=np.arange(0.0, 0.1001, 0.01)):
    """displace each state vertically so that eef_z - milk_z equals given height; report gripper out and cmd dz"""
    res = []
    for h in heights:
        d = np.zeros((len(X), 3)); d[:, 2] = h - (X[:, 51] - X[:, 9])
        X2, _, _ = displace(X, d)
        out = raw_out(Wt, X2.astype(np.float32)); cz = cart_cmd(X2, out)[:, 2]
        res.append((h, X2[:, 2].mean(), out[:, 7].mean(), (out[:, 7] > 0).mean(), cz.mean() * 1000, (cz > 0).mean(), np.clip(out[:, [1, 3, 5]], -1, 1).mean(0)))
    return res
for nm, X in [('TRAIN aligned', Atr), ('TARGET aligned', Atg)]:
    print(nm); print('   eef-milk  relz   grip_raw  frac_close  cmd_dz(mm)  frac_up  a1,a3,a5')
    for r in profile_by_height(W, X):
        print(f'   {r[0]:.3f}    {r[1]:.3f}  {r[2]:+6.2f}    {r[3]:.2f}       {r[4]:+6.2f}     {r[5]:.2f}   {r[6].round(2)}')
# single-input variation on aligned train states
base = raw_out(W, Atr)
print('single-input shifts on TRAIN aligned states (d grip raw, frac close, d a1,a3,a5 raw):')
for fname, idx in [('rel_z', 2), ('milk_z', 9), ('eef_z', 51)]:
    for delta in [-0.04, -0.02, 0.02, 0.04]:
        X2 = Atr.copy(); X2[:, idx] += delta; o2 = raw_out(W, X2)
        print(f'   {fname:7s} {delta:+.2f}: d grip {np.mean(o2[:, 7] - base[:, 7]):+.2f} close {(o2[:, 7] > 0).mean():.2f} | d a1,a3,a5 {np.mean(o2[:, [1, 3, 5]] - base[:, [1, 3, 5]], 0).round(2)}')
for delta in [-0.04, -0.02, 0.02, 0.04]:
    X2, dq, _ = displace(Atr, np.array([0, 0, delta]))
    X3 = Atr.copy(); X3[:, 14:35] = X2[:, 14:35]  # joints only (pos, cos, sin)
    o2 = raw_out(W, X3.astype(np.float32))
    print(f'   joints(pos,cos,sin) for dz {delta:+.2f}: d grip {np.mean(o2[:, 7] - base[:, 7]):+.2f} close {(o2[:, 7] > 0).mean():.2f} | d a1,a3,a5 {np.mean(o2[:, [1, 3, 5]] - base[:, [1, 3, 5]], 0).round(2)}')
    o3 = raw_out(W, X2.astype(np.float32))
    print(f'   ALL consistent        dz {delta:+.2f}: d grip {np.mean(o3[:, 7] - base[:, 7]):+.2f} close {(o3[:, 7] > 0).mean():.2f} | d a1,a3,a5 {np.mean(o3[:, [1, 3, 5]] - base[:, [1, 3, 5]], 0).round(2)}')
```