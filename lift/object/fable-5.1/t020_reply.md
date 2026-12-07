HYPOTHESIS: the target cube is ~17-20% larger and heavier; when held, the finger readings are wider and asymmetric, and the network's untrained response to the asymmetric finger direction suppresses its lift command, so the heavier cube hovers lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube because the descent leaves a lateral error along the finger axis uncorrected.

Adding the opening remap (slope 1.258 about the open limit) on top of the antisymmetrisation raises the target hover lift command further (0.00043→0.00067 overall, 0.00072/0.00073 for the two sag failures) with the approach still untouched (|Δa| 0.001) and no meaningful change in release-command frequency (0.24→0.26); the training policy would hover somewhat higher (command 0.00009→0.00024), which stays within the heights seen in training (95th percentile eef z 0.873, max 0.90). To turn these command changes into a predicted hover height, I will build a quasi-static equilibrium model from the data: shift each target hover state vertically in a kinematically consistent way (eef z, cube z and the joint angles via the data-estimated Jacobian pseudo-inverse, cos/sin recomputed) and find the height offset at which the edited policy's lift command equals the hold command the environment demanded in the recording; this predicts how much higher the cube would be held under each candidate (A alone, A+B 1.258, A+B 1.4). I will also attribute the change to hidden units to confirm the mechanism is a small set of finger-driven units feeding the lift joints.

```python
Jp = np.linalg.pinv(J)   # (7,3): joint change for a desired eef displacement
def shift_obs(O, dz):
    O2 = O.copy()
    dq = Jp @ np.array([0,0,dz])
    O2[:,47] += dz; O2[:,2] += dz
    O2[:,10:17] += dq; O2[:,17:24] = np.cos(O2[:,10:17]); O2[:,24:31] = np.sin(O2[:,10:17])
    return O2
# validate the shift model on training data: does shifting a hover state by -1cm reproduce the policy's response seen at lower actual heights? (sanity: vz should increase)
dzs = np.arange(-0.02, 0.0501, 0.005)
def eq_height(Wd, O, need):
    vals = np.array([vz(act_w(Wd, shift_obs(O, d))).mean() for d in dzs])
    # first crossing where command drops to 'need' (command decreases with height)
    idx = np.where(vals <= need)[0]
    if len(idx)==0: return dzs[-1], vals
    i = idx[0]
    if i==0: return dzs[0], vals
    # linear interp
    d = dzs[i-1] + (vals[i-1]-need)/(vals[i-1]-vals[i])*(dzs[i]-dzs[i-1])
    return d, vals
cands = {'orig':W, 'A':build(1.0), 'A+B1.258':build(1.258), 'A+B1.4':build(1.4)}
print('predicted hover-height shift (m) per target held episode (need = recorded hover command):')
res = {k:[] for k in cands}
for i in held_eps:
    O = otg[i,-100:,:]; need = vz(act(O)).mean()
    row = []
    for k,Wd in cands.items():
        d,_ = eq_height(Wd, O, need); res[k].append(d); row.append(d)
    print('  ep %2d cubez=%.4f  shifts: ' % (i, htg.cubez[i]) + '  '.join('%s=%+.3f'%(k,v) for k,v in zip(cands,row)))
for k in cands: print('%-9s mean shift %+.4f  min %+.4f' % (k, np.mean(res[k]), np.min(res[k])))
# sanity: response curve of original policy on ep 10 hover vs vertical shift
_, vals = eq_height(W, otg[10,-100:,:], 0); print('orig ep10 vz vs shift:', dict(zip(dzs.round(3), vals.round(5))))
```