HYPOTHESIS: The robot's slow command path (10 Hz sends, 0.2 s trajectories, about 9% slower loop) adds lag that the policy's feedback around the goal cannot tolerate, so the arm reaches goals 1-3 and then oscillates around them instead of holding; goal 0 separately stops about 0.07 m short in both environments.

The step-by-step trace of target rollout 1 shows the fingertip reaches about 0.03-0.05 m from the goal by step 60 and then keeps moving at 0.1-0.6 m/s for the rest of the rollout. The policy's own outputs keep swinging: the wrist roll action (a5) moves between about 0.45 and 1.15, the forearm roll action (a3) between 0.47 and 0.67, and the elbow action (a2) between -0.08 and -0.31, and the sent command differs from the measured joint by up to 0.2 rad on the roll joints. So the oscillation is a closed loop between the policy and the arm, concentrated in the distal joints. Next I will quantify this per joint for all rollouts in both environments: the standard deviation of each action and joint velocity after arrival, and the dominant oscillation period. If the target shows several times larger action swings on the same joints than training at a consistent period, that pins down which output pathways carry the instability.

```python
def tail_stats(obs, actions, L, k, start=150):
    n = min(int(L[k]), 400)
    if n - start < 60: start = max(60, n-80)
    a = actions[k, start:n, :6]
    base = 12 + 5*23
    qd = obs[k, start:n, base+7:base+13]
    return a.std(0), qd.std(0), start, n

def dom_period(x, dt):
    x = x - x.mean()
    if len(x) < 32: return np.nan
    F = np.abs(np.fft.rfft(x*np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), dt)
    i = np.argmax(F[2:]) + 2
    return 1.0/f[i]

jn = ['sh0','sh1','el0','el1','wr0','wr1']
print('TARGET: std of actions a0..a5 in the tail | std of joint vel (rad/s) | dominant period of a5, a3 (s, using mean loop dt)')
for k in range(20):
    sa, sq, s0, n = tail_stats(T['obs'], T['actions'], LT, k)
    tt = T['t'][k, s0:n]; dtm = np.nanmean(np.diff(tt))
    p5 = dom_period(T['actions'][k, s0:n, 5], dtm); p3 = dom_period(T['actions'][k, s0:n, 3], dtm); p2 = dom_period(T['actions'][k, s0:n, 2], dtm)
    print(f'{k:2d} g{int(T["goal_id"][k])} [{s0}:{n}] a_std {np.array2string(sa, precision=3)} qd_std {np.array2string(sq, precision=2)} period a5 {p5:.2f} a3 {p3:.2f} a2 {p2:.2f}')
print('TRAIN (first 12 + mean over all):')
SA = []; SQ = []
for k in range(100):
    sa, sq, s0, n = tail_stats(R['obs'], R['actions'], LR, k)
    SA.append(sa); SQ.append(sq)
    if k < 12:
        print(f'{k:2d} g{int(R["goal_id"][k])} succ {int(R["success"][k])} a_std {np.array2string(sa, precision=3)} qd_std {np.array2string(sq, precision=2)}')
SA = np.array(SA); SQ = np.array(SQ)
print('train mean a_std', SA.mean(0).round(3), ' 90th pct', np.percentile(SA, 90, axis=0).round(3))
print('train mean qd_std', SQ.mean(0).round(3), ' (includes +-0.05 rad/s obs noise => std 0.029)')
```