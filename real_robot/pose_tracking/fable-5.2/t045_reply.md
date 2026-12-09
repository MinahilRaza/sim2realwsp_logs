HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback has a loop gain well above 1 once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The reduction factor does not improve with a weaker velocity pathway: it is about 4.2 on a5 and 2.7 on a2 for averaging at 0.5, 0.35, 0.25 and 0.1, and the same with the velocity pathway at 0. So the remaining action swing on the recorded oscillation is not carried by velocity at all. With velocity at 0, positions, error and base inputs each leave under 0.006 of action std, while the recorded action history alone leaves 0.04 on a5. That points to the policy's dependence on its own past actions as the remaining amplifier, and my margin estimate from the real data cannot be raised by turning the velocity pathway down further. This is a gap in my account: the oscillation period of 10 steps equals the length of the action history, which may not be a coincidence. Next I will examine the internal recursion directly: at the hold points I will take the gains from the ten past actions to the current action and compute the eigenvalues of that recursion for the original and edited policies. An eigenvalue near magnitude 1 with a period near 10 steps would mean the policy has an internal resonance at the oscillation frequency, which would need its own treatment.

```python
def companion_eigs(Jp):
    """Recursion a_t = sum_l B_l a_{t-l} from the action-history columns (act_hist9 = lag 1 ... act_hist0 = lag 10)."""
    B = [Jp[:, 150 + 9*(10 - l): 159 + 9*(10 - l)] for l in range(1, 11)]       # B[l-1] = gain from lag l
    C = np.zeros((90, 90)); C[:9, :] = np.hstack(B); C[9:, :-9] = np.eye(81)
    ev = np.linalg.eigvals(C); order = np.argsort(-np.abs(ev)); return ev[order], B

def hold_jac(Wd, k):
    H = HOLD[k]; q, a, e, res = fixed_point(Wd, H['tgt'], H['q'], H['a'], f1x=H['f1x'])
    return jac(Wd, static_obs(q, H['tgt'], a, H['f1x']))

print('Internal recursion through the action history at hold points: leading eigenvalues (magnitude, period in steps)')
for name, Wv in [('original', Wn), ('F2 edited', WF2)]:
    for k in [1, 2, 3, 0]:
        Jp = hold_jac(Wv, k); ev, B = companion_eigs(Jp)
        lead = [(round(float(abs(e_)), 3), (round(float(2*np.pi/abs(np.angle(e_))), 1) if abs(np.angle(e_)) > 1e-6 else np.inf)) for e_ in ev[:8]]
        print(f'  {name:10s} goal k={k}: {lead}')
# per-lag self gains for a5 and a2 (original, goal 1): how the output reads its own past
Jp = hold_jac(Wn, 1); ev, B = companion_eigs(Jp)
for i, lab in [(5, 'a5 <- past a5'), (2, 'a2 <- past a2'), (3, 'a3 <- past a3'), (4, 'a4 <- past a4'), (1, 'a1 <- past a1')]:
    g = np.array([B[l][i, i] for l in range(10)]); print(f'  {lab}: lags 1..10 {g.round(3)}  sum {g.sum():+.2f}')
# frequency response of the internal recursion: gain of (I - A(w))^-1 at several periods, largest singular value restricted to arm outputs
print('  amplification by the internal recursion, max singular value of (I - A)^-1 [arm rows/cols], by period in steps:')
for name, Wv in [('original', Wn), ('F2 edited', WF2)]:
    Jp = hold_jac(Wv, 1); ev, B = companion_eigs(Jp); row = []
    for P in [4, 5, 6, 8, 10, 12, 15, 20, 40, 1e9]:
        z = np.exp(-2j*np.pi/P); A = sum(B[l]*z**(l + 1) for l in range(10)); M = np.linalg.inv(np.eye(9) - A)[:6, :6]
        row.append(f'{P if P < 1e8 else "DC"}: {np.linalg.svd(M, compute_uv=False)[0]:.2f}')
    print(f'    {name:10s} ' + '  '.join(row))
```