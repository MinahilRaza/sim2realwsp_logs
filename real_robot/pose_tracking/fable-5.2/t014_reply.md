HYPOTHESIS: The policy outputs a fast dither on the distal joints (period 10 steps) that the training reference generator's acceleration limit absorbs, but the robot sends the reference predicted 0.2 s ahead at 10 Hz, which turns that dither into real arm motion at exactly half the send rate; the motion feeds back through the observation and locks into a limit cycle around the goal.

The attribution shows the action oscillation is driven by the velocity inputs, not by positions or error. With only the joint velocities varying, the wrist roll action keeps a std of 0.10 of its 0.145; with only tip velocity varying, the elbow action a2 keeps 0.067 (more than its 0.048 total, so the two velocity groups partly cancel there). Positions, error and goal each leave under 0.006, and the action history alone leaves 0.04 on a5. The same ranking holds in training at about one fifth of the amplitude, so the loop runs through the arm via the policy's velocity feedback, and it is the same pathway in both environments. Separately, the standing offset near the goal needs checking, because training settles 0.04-0.05 m away, right at the success threshold. Next I will compute the true fingertip distance from the clean simulated joints by forward kinematics, the direction of the offset, and what the unused body outputs command while holding, to see whether the offset is the policy waiting for a body motion that never comes.

```python
ORIG = np.array([(0.292,0,0.188),(0,0,0),(0.3385,0,0),(0.4033,0,0.075),(0,0,0),(0,0,0),(0.11745,0,0.01482)])
AXES = (2,1,1,0,1,0,1)
TIP = np.array([0.104684, 0.0, -0.053345])
def rot(a, ax):
    c, s_ = np.cos(a), np.sin(a); z = np.zeros_like(a); o = np.ones_like(a)
    if ax == 0: e = (o,z,z, z,c,-s_, z,s_,c)
    elif ax == 1: e = (c,z,s_, z,o,z, -s_,z,c)
    else: e = (c,-s_,z, s_,c,z, z,z,o)
    return np.stack(e, -1).reshape(*a.shape, 3, 3)
def fk(q7):
    q7 = np.asarray(q7, float)
    Rm = np.broadcast_to(np.eye(3), (*q7.shape[:-1], 3, 3)).copy(); p = np.zeros((*q7.shape[:-1], 3))
    jp, ja = [], []
    for i, ax in enumerate(AXES):
        p = p + (Rm @ ORIG[i][:, None])[..., 0]
        jp.append(p); ja.append(Rm[..., :, ax])
        Rm = Rm @ rot(q7[..., i], ax)
    p = p + (Rm @ TIP[:, None])[..., 0]
    jp = np.stack(jp, -2); ja = np.stack(ja, -2)
    J = np.swapaxes(np.cross(ja, p[..., None, :] - jp), -1, -2)
    return p, J

# check FK against the robot log tip_b
d = logs[1]; q7 = d[[f'arm_q[{i}]' for i in range(7)]].values.astype(float)[:300]
tipb = d[[f'tip_b[{i}]' for i in range(3)]].values.astype(float)[:300]
print('FK check vs robot tip_b: max err', np.abs(fk(q7)[0] - tipb).max())

DEFQ = np.array([0.0, -3.14, 3.06, 0.0, 0.0, 0.0, 0.0])
b5 = 12 + 5*23
rows = []
for k in list(range(0, 12)) + [37, 38, 53, 93]:
    n = int(LR[k])
    q6 = R['arm_q'][k, :n]                          # clean, end of step
    f1x = R['obs'][k, :n, b5+6] + DEFQ[6]
    tip, _ = fk(np.c_[q6, f1x])
    tgt = R['obs'][k, :n, b5+14:b5+17]              # target in base frame (body fixed -> constant)
    e = tgt - tip
    dist = np.linalg.norm(e, axis=1)
    a = R['actions'][k, :n]
    rows.append(dict(k=k, succ=int(R['success'][k]), goal=np.round(R['goal'][k], 2), d_true_last50=dist[-50:].mean(), d_true_max_last50=dist[-50:].max(),
                     off_x=e[-50:, 0].mean(), off_y=e[-50:, 1].mean(), off_z=e[-50:, 2].mean(),
                     a_pitch=a[-50:, 6].mean(), a_roll=a[-50:, 7].mean(), a_height=a[-50:, 8].mean(), held=int(np.nansum(R['hold_held'][k, :n]) > 0)))
print(pd.DataFrame(rows).round(3).to_string())

# all training rollouts: true final distance distribution
dfin = []
for k in range(100):
    n = int(LR[k]); q6 = R['arm_q'][k, :n]; f1x = R['obs'][k, :n, b5+6]
    tip, _ = fk(np.c_[q6, f1x]); tgt = R['obs'][k, :n, b5+14:b5+17]
    dfin.append(np.linalg.norm(tgt - tip, axis=1)[-50:].mean())
dfin = np.array(dfin)
print('true final distance over 100 training rollouts: percentiles 5/25/50/75/95:', np.percentile(dfin, [5,25,50,75,95]).round(3), ' n>0.05:', (dfin > 0.05).sum())
```