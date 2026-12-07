HYPOTHESIS: robot0's joint damping is halved in the target environment. Candidate A removes about 75% of the one-step motion error where robot0's commands are unsaturated (sum of squared errors 13.8 → 3.4 on target states) and about 55% overall. The remaining error comes partly from strongly saturated commands (|pre| > 1.5: 6.9 → 6.5) and possibly from the side effects of freezing 14 units.

Robot0's speeds in the target confirm the mechanism. The 99th percentile of |v| is 0.26–0.29 rad/s vs 0.13–0.16 in training, and 1.6% of joint-steps exceed 0.25 rad/s, which never happens in training. Training speeds stay below the saturated steady speed 0.05·kp/kd = 0.177 rad/s. To see how much of A's residual is avoidable, I will compare it against two idealised (non-network) command laws computed directly from the original outputs: V1 = clip(s·pre − K·v), which A tries to implement and which includes the clip limitation, and V2 = clip(s·clip(pre) − K·v), the exact emulation, which would need a clip before the correction. If A's error is close to V1's, the unit freezing is cheap and saturation is the remaining issue. If A is much worse than V1, the frozen units cost too much and I should look for a cheaper implementation.

```python
def mismatch_virtual(d, s=0.87, K=2.0):
    o = d['obs'].reshape(-1,119); pre = preclip(W, o)[:, 0:7]; v = o[:, 40:47]
    a_orig = np.clip(pre,-1,1)
    v_star = TR[2]*0.05*a_orig + TR[3]*v
    out = {}
    for lab_, a_new in [('unfixed', a_orig), ('V1 clip(s*pre-Kv)', np.clip(s*pre - K*v, -1, 1)), ('V2 clip(s*clip(pre)-Kv)', np.clip(s*a_orig - K*v, -1, 1)),
                       ('A (network)', act(A, o)[:, 0:7])]:
        v_new = TG[2]*0.05*a_new + TG[3]*v
        out[lab_] = np.sqrt(((v_new - v_star)**2).mean())
    return out
for name,d in [('train',tr),('target',tg)]:
    print(name, {k: round(float(v),4) for k,v in mismatch_virtual(d).items()})
# how much do frozen units alone change robot0 arm actions (no damping, no s)
A_freeze_only = build_A(s=1.0, K=0.0)
for name,d in [('train',tr),('target',tg)]:
    o = d['obs'].reshape(-1,119)
    print(name, 'freeze-only mean|dA| robot0 arm %.4f, robot1 arm %.4f' % (np.abs(act(A_freeze_only,o)-act(W,o))[:,0:7].mean(), np.abs(act(A_freeze_only,o)-act(W,o))[:,8:15].mean()))
```