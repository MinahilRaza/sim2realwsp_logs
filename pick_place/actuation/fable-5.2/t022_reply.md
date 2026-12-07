HYPOTHESIS: The target environment makes the arm about 0.71x as fast (the joint controller behaves like the training one slowed in time by 0.71) and delays every action by two control steps; the policy's gripper decisions depend on the joint speed it reads, so the slower arm produces premature closing and sustained finger oscillation during the approach, which causes most failed grasps.

The start-of-motion transient supports the time-scaling picture: joint 3's speed in the target rises 0, 0.05, 0.08, 0.09, 0.10, 0.11 rad/s and, divided by 0.71, follows the training rise (0, 0.09, 0.13, 0.14, 0.15, 0.16) slightly stretched, and the accelerations are roughly half. For the gripper cue only the velocity scale matters: on the matched approach states, dividing velocity by 0.65, 0.71 or 0.78 gives 2%, 3% and 7% close commands (training 10%, uncorrected target 28%), while rescaling acceleration changes nothing (and alone does nothing), so the edit is not sensitive to the exact factor and I will leave acceleration untouched. Before building the edit I need to check its side effect on the other gripper decision, the release over the compartment, because an earlier table suggested fewer "open" commands there under the corrected reading. I will compare, along the carry of each episode that reaches the compartment, the carton position at which the gripper command first turns to "open" in training, in the target as recorded, and in the target under the corrected reading. If the corrected reading releases at about the training position, the edit is safe for placing; if it releases much later, the carton could overshoot the compartment and I must account for that.

```python
cf78 = cf_variant(obs_tg, c_v=0.78); cf65 = cf_variant(obs_tg, c_v=0.65)
def release_info(obs, out, phases, e):
    lift = np.argmax(phases[e, :, 2]) if phases[e, :, 2].any() else -1
    if lift < 0: return None
    # first step after lift with a7 < 0 for 2 consecutive steps
    t = first_sustained(out[e, :, 7] < 0, start=lift, n=2)
    # step at which grasp contact is lost for good after lift
    g = phases[e, :, 1]
    last_g = np.max(np.nonzero(g)[0])
    return lift, t, obs[e, t, MP] if t >= 0 else None, last_g, obs[e, min(last_g + 1, 499), MP]
print('TRAIN (first 40 eps): lift step | first sustained open cmd step, carton (x,y,z) there | last grasp step, carton there | final carton pos | success')
ys_tr = []
for e in range(100):
    r = release_info(obs_tr, bt_all, tr['phases'], e)
    if r is None or r[1] < 0: continue
    ys_tr.append(np.r_[r[2], r[1] - r[0], obs_tr[e, -1, MP], tr['success'][e], obs_tr[e, r[1], EP]])
ys_tr = np.array(ys_tr)
print('  n', len(ys_tr), ' carton y at first open cmd: median', np.round(np.median(ys_tr[:, 1]), 3), ' 10-90%', np.round(np.percentile(ys_tr[:, 1], [10, 90]), 3),
      ' carton z:', np.round(np.median(ys_tr[:, 2]), 3), ' steps after lift:', np.median(ys_tr[:, 3]))
print('  final carton y: median', np.round(np.median(ys_tr[:, 5]), 3), ' 10-90%', np.round(np.percentile(ys_tr[:, 5], [10, 90]), 3), ' final x 10-90%', np.round(np.percentile(ys_tr[:, 4], [10, 90]), 3))
print('\nTARGET per episode with lift: lift | recorded: open-cmd step, carton y,z | cf vel/0.71: open-cmd step, carton y,z | cf 0.78 step | cf 0.65 step | last grasp step | final carton (x,y) | success')
for e in range(20):
    r = release_info(obs_tg, base_out, tg['phases'], e)
    if r is None: continue
    rc = release_info(obs_tg, cf71, tg['phases'], e); r78 = release_info(obs_tg, cf78, tg['phases'], e); r65 = release_info(obs_tg, cf65, tg['phases'], e)
    f = lambda rr: f'{rr[1]:4d} y={rr[2][1]:+.3f} z={rr[2][2]:.3f}' if rr[1] >= 0 else '  none'
    print(f' ep{e:2d} lift {r[0]:3d} | {f(r)} | {f(rc)} | {r78[1]:4d} | {r65[1]:4d} | last grasp {r[3]:3d} | final ({obs_tg[e,-1,MP][0]:+.3f},{obs_tg[e,-1,MP][1]:+.3f}) | {int(tg["success"][e])}')

# joint speeds at the release moment in training vs target (read speeds)
print('\njoint velocity (rad/s) at the first sustained open command after lift:')
vt = np.array([obs_tr[e, release_info(obs_tr, bt_all, tr['phases'], e)[1], JV] for e in range(100) if release_info(obs_tr, bt_all, tr['phases'], e) is not None and release_info(obs_tr, bt_all, tr['phases'], e)[1] >= 0])
vg = np.array([obs_tg[e, release_info(obs_tg, base_out, tg['phases'], e)[1], JV] for e in range(20) if release_info(obs_tg, base_out, tg['phases'], e) is not None and release_info(obs_tg, base_out, tg['phases'], e)[1] >= 0])
print('  train median :', np.round(np.median(vt, 0), 3)); print('  target median:', np.round(np.median(vg, 0), 3), ' /0.71:', np.round(np.median(vg, 0) / 0.71, 3))
```