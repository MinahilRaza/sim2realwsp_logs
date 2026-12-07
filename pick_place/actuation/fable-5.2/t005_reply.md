HYPOTHESIS: The target environment has an actuation change: a dead time of about two control steps plus a lower steady-state joint speed (about 0.70x for joints 0, 1, 3-6, and much lower for joint 2), so the arm lags the policy's timed, saturated commands and the reach, grasp and lift happen late or fail.

The saturated-run measurement gives a clean number: with the action held at ±1 the joints move about 0.0080 rad per step in training but only about 0.0057 in the target, a ratio of 0.70-0.72 for six joints, while joint 2 shows 0.15-0.31, which is suspicious and could be a weak joint or a joint pushing against a limit or contact. The observations are mutually consistent at lag 0 in the target (joint_vel matches finite differences, end-effector position matches the kinematic fit best at lag 0), so the change is in actuation, not in sensing. The kinematic fit is slightly worse on the target (0.9 mm versus 0.06 mm), which may just be extrapolation to new configurations. I will now look at joint 2 specifically (where its saturated runs occur, its position range against the training range, and its tracking), and print time series of a matched failing episode in both environments to see what the arm and carton actually do. If joint 2 is slow everywhere it is a per-joint actuator fault; if only near a particular position, it is a limit or contact.

```python
# Joint 2 analysis: where do saturated runs occur and what is the speed as a function of time/position
def sat_records(obs, act, j, L=6):
    q = obs[:, :, JP]; dq = q[:, 1:] - q[:, :-1]
    a = act[:, :, j]; rec = []
    for e in range(a.shape[0]):
        run = 0; sgn = 0
        for t in range(498):
            s = np.sign(a[e, t]) if abs(a[e, t]) > 0.999 else 0
            if s != 0 and s == sgn: run += 1
            else: run = 1 if s != 0 else 0; sgn = s
            if run >= L:
                rec.append((e, t, sgn, q[e, t, j], dq[e, t, j] * sgn))
    return np.array(rec)
for j in (2, 1, 3):
    rt = sat_records(obs_tr, act_tr, j); rg_ = sat_records(obs_tg, act_tg, j)
    print(f'\njoint {j}: saturated-run speed by time window (median dq*sign per step), train | target')
    for (a0, a1) in [(0, 50), (50, 100), (100, 150), (150, 250), (250, 500)]:
        mt = rt[(rt[:, 1] >= a0) & (rt[:, 1] < a1)]; mg = rg_[(rg_[:, 1] >= a0) & (rg_[:, 1] < a1)]
        f = lambda m: (f'{np.median(m[:,4]):.5f} (n={len(m)}, +frac {np.mean(m[:,2]>0):.2f}, q med {np.median(m[:,3]):.2f})' if len(m) else 'none')
        print(f'  steps {a0}-{a1}: {f(mt)} | {f(mg)}')
    print(f'  q range train [{obs_tr[:,:,JP][:,:,j].min():.3f}, {obs_tr[:,:,JP][:,:,j].max():.3f}]  target [{obs_tg[:,:,JP][:,:,j].min():.3f}, {obs_tg[:,:,JP][:,:,j].max():.3f}]')

# time series of matched episode 2 (train success, target failure: reach only)
def show(e, steps):
    MP = OBS_FIELDS['milk_pos']; GQ = OBS_FIELDS['gripper_qpos']
    print(f'\nEPISODE {e}: step | TRAIN eef_pos, milk_pos, grip, a7, phases | TARGET eef_pos, milk_pos, grip, a7, phases')
    for t in steps:
        pt = ''.join('X' if p else '.' for p in tr['phases'][e, t]); pg = ''.join('X' if p else '.' for p in tg['phases'][e, t])
        print(f'{t:4d} | {np.round(obs_tr[e,t,EP],3)} {np.round(obs_tr[e,t,MP],3)} {obs_tr[e,t,GQ][0]:.3f} {act_tr[e,t,7]:+.2f} {pt} | '
              f'{np.round(obs_tg[e,t,EP],3)} {np.round(obs_tg[e,t,MP],3)} {obs_tg[e,t,GQ][0]:.3f} {act_tg[e,t,7]:+.2f} {pg}')
show(2, list(range(0, 200, 8)) + list(range(200, 500, 30)))
```