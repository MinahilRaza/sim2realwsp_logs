HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency. While the force-limited handle turns slowly, the free hand orientation runs ahead of it, and the policy, reading turning progress from hand orientation, switches to its pull phase before the latch. The latency separately makes the policy's velocity/acceleration feedback oscillate with little stability margin.

The orientation-reading edit (R1.0) passes its checks.

- **Phase switch intact.** In training a1 still drops on schedule: 0.61 at hinge 0.1–0.2 and −0.05 beyond, the same as the original. In target successes it pushes a little more through the latch region (0.83 vs 0.72 at handle 1.13–1.4).
- **Stability unchanged.** The target turn fast mode is 0.896/0.984 against 0.901/0.983 originally.
- **Gain family is weaker.** The best gain candidate tolerates less lead (a1 0.88 at +0.4 and 0.69 at +0.6, against 0.94 and 0.88 for R1.0). It also adds sliding motion and slightly worsens stability, without addressing the misread.

R1.0 is therefore my primary fix. The remaining question is whether to add a latency-side damping component for robustness, since the target fast mode sits close to instability (90th percentile 0.98).

Next I compare three variants on top of R1.0: halving the velocity and acceleration inputs, halving only the acceleration input, and removing the acceleration input. For each I report:

- the stability model in both environments;
- lead tolerance and the phase-binned a1 (to confirm the reading fix is preserved);
- the change in phase-averaged mean actions (low-frequency effect) in training and target.

A damping add-on is worth including only if it clearly improves the 90th-percentile stability margin while shifting phase-mean actions by no more than about 0.05.

```python
def with_vel(Wbase, vs=1.0, as_=1.0):
    Wd = {k: v.copy() for k, v in Wbase.items()}
    Wd['W0'][:, 35:42] *= vs; Wd['W0'][:, 42:49] *= as_
    return Wd
VAR = {'R1.0': RS['R1.0'], 'R1.0+vel.5acc.5': with_vel(RS['R1.0'], .5, .5), 'R1.0+acc.5': with_vel(RS['R1.0'], 1, .5), 'R1.0+acc0': with_vel(RS['R1.0'], 1, 0.)}
def phase_means(Wd, O, eps):
    out=[]
    for lab, cond in [('reach', lambda o: o[:,13]<0.02), ('turn', lambda o: (o[:,13]>0.05)&(o[:,13]<1.13)&(o[:,6]<0.05)), ('pull', lambda o: o[:,6]>0.1)]:
        S = np.concatenate([O[e][cond(O[e])] for e in eps]); out.append(policy_act(Wd, S).mean(0))
    return np.array(out)
pm0_tr = phase_means(Wo, O_tr, trS[:40]); pm0_tg = phase_means(Wo, O_tg, [e for e in range(20) if e!=9])
for name, Wd in VAR.items():
    a = eval_model(Wd,'turn','tg'); b = eval_model(Wd,'reach','tg'); c = eval_model(Wd,'turn','tr'); dd = eval_model(Wd,'reach','tr')
    tol = [policy_act(Wd, S_l_tg + L*dl1[None])[:,1].mean() for L in [0.4, 0.8]]
    dtr = np.abs(phase_means(Wd, O_tr, trS[:40]) - pm0_tr).max(1); dtg = np.abs(phase_means(Wd, O_tg, [e for e in range(20) if e!=9]) - pm0_tg).max(1)
    print(f'{name:16s} stab tg turn {a[0]:.3f}/{a[1]:.3f} reach {b[0]:.3f}/{b[1]:.3f} | tr turn {c[0]:.3f}/{c[1]:.3f} reach {dd[0]:.3f}/{dd[1]:.3f} | tol a1@+.4/+.8 {np.round(tol,2)} | max |d phase-mean a| tr {np.round(dtr,2)} tg {np.round(dtg,2)}')
    print(f'{"":16s} a1 by phase train {a1_phase(Wd,O_tr,trS)} tg succ {a1_phase(Wd,O_tg,succ)}')
```