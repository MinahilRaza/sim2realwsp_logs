HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50, critically damped) plus about 2 steps of action latency. The latency turns the policy's fast velocity feedback into a lightly damped period-about-9 oscillation, and the halved servo stiffness halves the torque behind every corrective action, so on harder door placements the hand tilts and the turn stalls before the latch.

The rebuilt linearized model reproduces my earlier numbers closely:

| Phase / env | Fast-mode modulus (median) | Period (steps) |
|---|---|---|
| Training, turn | 0.774 | 2.7 |
| Target, turn | 0.902 | 9.3 |
| Training, reach | 0.748 | 2.0 |
| Target, reach | 0.874 | 8.7 |

The fitted end-effector Jacobians are good (R² mostly above 0.85; a few quaternion components in the turn phase are weaker at about 0.55–0.6). So I can use the model to size an output-strength fix and check its stability.

Next I compare six candidates in both plant models. Arm output gain is set to √2 (matching joint speed) or 2 (matching static torque). Each is tried alone and with the policy's joint-velocity and joint-acceleration inputs halved, which reduces the derivative feedback that the latency turns into oscillation. The comparison also includes velocity halving alone and gain 2 on only the force and orientation joints (0–3 and 5). A candidate is acceptable if the target turn-phase fast mode stays clearly below 1 (median 0.9 or less, 90th percentile below 1). I will also report how often the arm outputs saturate during the turn, since saturation caps the extra force any gain can add.

```python
def make_edit(kvec=None, vel_scale=1.0, Wbase=None):
    Wd = {k: v.copy() for k, v in (Wbase or Wo).items()}
    if kvec is not None:
        kv = np.ones(8); kv[:7] = kvec
        Wd['W2'] = Wd['W2'] * kv[:, None]; Wd['b2'] = Wd['b2'] * kv
    if vel_scale != 1.0:
        Wd['W0'] = Wd['W0'].copy(); Wd['W0'][:, 35:49] *= vel_scale
    return Wd
r2 = np.sqrt(2)
CANDS = {
 'orig': make_edit(),
 'k=sqrt2': make_edit(np.full(7, r2)),
 'k=2': make_edit(np.full(7, 2.0)),
 'vel.5': make_edit(None, 0.5),
 'k=sqrt2+vel.5': make_edit(np.full(7, r2), 0.5),
 'k=2+vel.5': make_edit(np.full(7, 2.0), 0.5),
 'k=2(j0-3,5)+vel.5': make_edit(np.array([2,2,2,2,1,2,1.]), 0.5),
}
def eval_model(Wd, ph, env, sub=2):
    kp, kd, d = PL[env]; S = ST[(ph, env)][::sub]
    r = np.array([closed_loop_eigs(Wd, o, ph, kp, kd, d) for o in S])
    return np.median(r[:,0]), np.percentile(r[:,0],90), np.median(r[:,1]), (r[:,0]>1).mean()
print('candidate               | target turn: med p90 per frac>1 | target reach: med p90 | train turn: med p90 | train reach med p90 | tg-turn sat frac j0..j6')
TS = np.concatenate([O_tg[e][(O_tg[e,:,13]>0.3)&(O_tg[e,:,13]<1.1)] for e in range(20) if e!=9])
for name, Wd in CANDS.items():
    a = eval_model(Wd,'turn','tg'); b = eval_model(Wd,'reach','tg'); c = eval_model(Wd,'turn','tr'); dd = eval_model(Wd,'reach','tr')
    sat = (np.abs(raw_act(Wd, TS)[:, :7]) >= 1).mean(0)
    print(f'{name:22s}| {a[0]:.3f} {a[1]:.3f} {a[2]:4.1f} {a[3]:.2f} | {b[0]:.3f} {b[1]:.3f} | {c[0]:.3f} {c[1]:.3f} | {dd[0]:.3f} {dd[1]:.3f} | {np.round(sat,2)}')
```