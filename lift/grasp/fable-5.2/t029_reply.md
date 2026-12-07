HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy under-reaches towards the cube laterally and forward by a fixed fraction, so far-side cubes are met with a finger on or beside them and near cubes are pinched behind the grip site; the heavy cube turns these into jams, stalls and pivot-out drops, and held cubes also sag under the extra load.

The last run exposes the weak point of remapping the lateral reading everywhere: the lift command depends on the g2c y reading (plus 10 mm changes the pre-lift a1 by +0.17, minus 10 mm by -0.13), so an expansion that leaves a perceived offset of 11-13 mm for far-side cubes would weaken the lift onset just where the heavy cube already stalls (pre-lift a1 for far-side cubes moves from 0.00 to +0.19 with factor 1.3). The lateral placement and the lift decision both read g2c y, but they need not read it through the same first-layer units. I will therefore do a unit-level path analysis: for each of the 256 first-layer units, patch in only that unit's response to a shifted g2c y and measure two effects separately, the change in lateral drive on approach states and the change in the lift command on grasp states (pre-lift states and the episode 6 stall). If the lateral effect is carried by units that contribute little to the lift suppression, I can apply the corrected cube reading only to those units, which moves the gripper's lateral aim without touching what the lift decision reads.

```python
W0o, b0o, W1o, b1o, W2o, b2o = [W[n] for n in NAMES]

def forward_from_h0(h0):
    h1 = np.tanh(h0 @ W1o.T + b1o)
    return h1 @ W2o.T + b2o

def unit_patch_effects(S, obs_idx, delta):
    """effect on raw outputs of letting only unit u see obs[obs_idx] shifted by delta (others see the original)"""
    x = normalize(S)
    pre0 = x @ W0o.T + b0o
    h0 = np.tanh(pre0)
    out0 = forward_from_h0(h0)
    dpre = np.zeros_like(pre0)
    for i, d in zip(obs_idx, delta):
        dpre += np.outer(np.full(len(S), d / sd[i]), W0o[:, i])
    h0p = np.tanh(pre0 + dpre)
    eff = np.zeros((256, 8))
    for u in range(256):
        h = h0.copy(); h[:, u] = h0p[:, u]
        eff[u] = (np.clip(forward_from_h0(h), -1, 1) - np.clip(out0, -1, 1)).mean(axis=0)
    full = (np.clip(forward_from_h0(h0p), -1, 1) - np.clip(out0, -1, 1)).mean(axis=0)
    return eff, full

lat_w = Jy * ss_gain * 1000        # mm/step per action unit (approach configuration)
# (1) lateral effect on approach states, g2c y +5 mm
effA, fullA = unit_patch_effects(SA[:400], [8], [0.005])
latA = effA[:, :7] @ lat_w
print('approach: full effect of g2c y +5 mm on lateral drive %.3f mm/step; sum of single-unit effects %.3f' % (fullA[:7] @ lat_w, latA.sum()))
# (2) lift effect on grasp states: pre-lift states and ep 6 stall, g2c y +10 mm and -10 mm
GS = np.concatenate([PL, S6])
effG, fullG = unit_patch_effects(GS, [8], [0.010])
effGm, fullGm = unit_patch_effects(GS, [8], [-0.010])
print('grasp states: full effect of g2c y +10 mm on a1 %+.3f (sum of unit effects %+.3f); of -10 mm %+.3f (sum %+.3f)' % (fullG[1], effG[:, 1].sum(), fullGm[1], effGm[:, 1].sum()))

order = np.argsort(-np.abs(latA))
print('\ntop units by lateral effect (approach) and their lift effect (grasp states):')
print(' unit | lateral mm/step | cum frac lateral | d a1 (+10mm) | d a1 (-10mm) | d a7 (+10mm) | W0[u,8] (per sd)')
cum = 0
for u in order[:30]:
    cum += latA[u]
    print(f' {u:4d} | {latA[u]:+.4f} | {cum/latA.sum():.3f} | {effG[u,1]:+.4f} | {effGm[u,1]:+.4f} | {effG[u,7]:+.4f} | {W0o[u,8]:+.3f}')
orderL = np.argsort(-np.abs(effG[:, 1]))
print('\ntop units by lift effect (grasp states, +10 mm):')
cumL = 0
for u in orderL[:20]:
    cumL += effG[u, 1]
    print(f' {u:4d} | d a1 {effG[u,1]:+.4f} | cum frac {cumL/effG[:,1].sum():.3f} | lateral effect {latA[u]:+.4f} (rank {int(np.where(order==u)[0][0])})')
print('\ncorrelation between unit lateral effect and unit lift effect: %.3f' % np.corrcoef(latA, effG[:, 1])[0, 1])
```