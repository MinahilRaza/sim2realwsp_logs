HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel cues, and the finger-feedback brake reacts too late through the delay. Together with a final descent that is ~3× slower, the gripper closes before the fingertips reach the carton.

The extended closure probe reproduces the failure clearly. With original weights, the first full closure is well placed in 3/100 initial states on the target plant (72 close above the carton, 24 off-centre) versus 77/100 on the train plant. vel ×1.4 + finger predictor raises good closures to 42 and nearly eliminates off-centre closures (24 → 5), but 53 still close high. On the train plant the edit makes the policy hesitate (40 never close), confirming it is calibrated to the softer plant. The remaining high closures point at the final descent: recorded descent near the carton is ~3× slower in target, more than the 0.72 servo ratio explains. If the arm is not saturated in that final descent, the policy itself commands a slower descent there, and an arm-side lever (output gain or damping) could help. If it is saturated, the gripper side is the only place left. I will measure, in recorded rollouts and in the probe, the descent speed and joint saturation while rel z goes from 10 to 7.5 cm.

```python
def descent_stats_rec(obs, act, ph, n):
    vz, sat, amag = [], [], []
    for e in range(n):
        relz = (obs[e, :, 51] - obs[e, :, 9]) * 100; lat = np.linalg.norm(obs[e, :, 49:51] - obs[e, :, 7:9], axis=1) * 100
        g0 = np.argmax(ph[e, :, 1]) if ph[e, :, 1].any() else 300
        m = np.where((relz[:g0] < 10) & (relz[:g0] > 7.5) & (lat[:g0] < 4))[0]
        if len(m) < 2: continue
        vz.append(np.diff(obs[e, :, 51])[m[:-1]].mean() * 100)
        sat.append((np.abs(act[e, m, :7]) > 0.98).mean(0)); amag.append(np.abs(act[e, m, :7]).mean(0))
    return np.median(vz), np.mean(sat, 0), np.mean(amag, 0), len(vz)
for nm_, ob, ac, ph, n in [('train', obs_tr, act_tr, ph_tr, 100), ('target', obs_tg, act_tg, ph_tg, 20)]:
    v_, s_, m_, k_ = descent_stats_rec(ob, ac, ph, n)
    print('%s recorded (n=%d): vz median %.3f cm/step | sat frac per joint %s | mean|a| %s' % (nm_, k_, v_, np.round(s_, 2), np.round(m_, 2)))
# eef z velocity contribution: which joints drive descent? local regression of d eef_z on dq over all recorded pre-grasp steps
X_ = []; Y_ = []
for e in range(100):
    g0 = np.argmax(ph_tr[e, :, 1]) if ph_tr[e, :, 1].any() else 300
    dq = np.diff(obs_tr[e, :g0, 14:21], axis=0); dz = np.diff(obs_tr[e, :g0, 51])
    X_.append(dq); Y_.append(dz)
X_ = np.vstack(X_); Y_ = np.concatenate(Y_)
cz = np.linalg.lstsq(X_, Y_, rcond=None)[0]
print('approx d eef_z / d q_j (m/rad):', np.round(cz, 3))
```