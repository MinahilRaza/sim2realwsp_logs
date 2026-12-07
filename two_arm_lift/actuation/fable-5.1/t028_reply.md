HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.6 vs ≈1.1, kp unchanged; robot1 unchanged); due to per-step target re-anchoring the arm responds ~1.7–1.8× more strongly per unit command and carries momentum, so robot0 overshoots and knocks/tilts the pot.

The final edit is saved (c=3, α=1.5): the robot0 self-damping slopes are now −6.6/−3.0/−4.7/−7.2/−6.5/−5.0/−4.3 per rad/s, cross-slopes and robot1 slopes are unchanged (≤0.03), and the action changes are concentrated in the approach/lift phases of robot0 (mean 0.15–0.18) while the gripper and robot1 only carry the ablation cost (0.03–0.06). One remaining risk is a systematic bias from freeing 14 units during the long holding phase; I check the signed mean change per action (ablation only, without the damping pathway) per phase — any consistent offset above ~0.02 on a load-bearing joint would warrant choosing different units — and I also verify the damping term itself has near-zero mean in the hold phase (velocities are symmetric around zero there).

```python
def build_ablation_only():
    Wb = {k: load_original(k).copy() for k in NAMES}
    H0a = np.tanh(X_all@Wb['W0'].T + Wb['b0']); H1a = np.tanh(H0a@Wb['W1'].T + Wb['b1'])
    m0a = H0a.mean(0); m1a = H1a.mean(0)
    for m in free1: Wb['b2'] = Wb['b2'] + Wb['W2'][:,m]*m1a[m]; Wb['W2'][:,m] = 0.0
    for k in free0: Wb['b1'] = Wb['b1'] + Wb['W1'][:,k]*m0a[k]; Wb['W1'][:,k] = 0.0
    return Wb
WA = build_ablation_only()
for name,d in [('train',tr),('target',tg)]:
    O = d['obs'].reshape(-1,119); X = normalize(O); P = np.concatenate([phase_of(d['phases'][i]) for i in range(d['obs'].shape[0])])
    da_abl = actions_from(WA,X)-actions_from(W,X); da_full = actions_from(Wcur,X)-actions_from(W,X)
    for p,pn_ in enumerate(['approach','grasping','lifting','holding']):
        sel=P==p
        print(f"{name} {pn_:9s} ablation signed mean da: {da_abl[sel].mean(0).round(3)}")
    sel=P==3; print(f"{name} holding: full-edit signed mean da robot0 joints {da_full[sel,:7].mean(0).round(3)}; mean|v0| {np.abs(O[sel,40:47]).mean(0).round(3)}")
```