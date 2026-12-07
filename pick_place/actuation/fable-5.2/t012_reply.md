HYPOTHESIS: The target environment delays every action by two control steps and makes the arm about 0.71x as fast; the policy reads the arm's own motion (joint velocity and acceleration) as a cue for the gripper, so the slower, delayed arm makes it command "close" during the approach even with fully open, still fingers, and the delayed finger loop then turns this into flapping.

The sweep changes my picture of the gripper problem: with the finger opening and finger velocity set to identical values (fully open, at rest), the gripper command is negative in the training approach states (median -0.72, positive in only 10% of states) but positive in the target approach states (median +0.21, positive in 74%). So the premature closing is not produced by the finger feedback alone; other inputs that differ in the target push the gripper command up by about one unit. The prime suspect is the arm's velocity and acceleration, which are lower and delayed in the target. To localise this, I will match each target approach state to the training state of the same episode with the nearest joint configuration, and then swap one input group at a time from the matched training state into the target state and see which swap restores the training command; I will also test the physical counterfactual of dividing joint velocity by 0.71. If swapping or rescaling joint velocity restores the "open" command, the policy's reading of arm speed is the component to edit.

```python
# match each target approach state to the nearest-configuration state of the same training episode (before training grasp)
pairs = []
for e in range(20):
    gt = tr['phase_first_step'][e, 1]; gt = gt if gt >= 0 else 150
    gg = tg['phase_first_step'][e, 1]; gg = gg if gg >= 0 else 150
    # target: approach steps until the hand is within reach, limit to steps 8..min(gg-5, 120)
    qtr = obs_tr[e, 3:gt - 3, JP]
    for t in range(8, min(gg - 5, 120)):
        d = np.linalg.norm(qtr - obs_tg[e, t, JP], axis=1)
        k = int(np.argmin(d))
        if d[k] < 0.03:
            pairs.append((e, t, k + 3, d[k]))
pairs = np.array(pairs)
print('matched pairs:', len(pairs), ' median joint distance', np.median(pairs[:, 3]))
E = pairs[:, 0].astype(int); Tg = pairs[:, 1].astype(int); Tr = pairs[:, 2].astype(int)
O_tg = obs_tg[E, Tg]; O_tr = obs_tr[E, Tr]
out_tg = policy_forward(W, O_tg)[5]; out_tr = policy_forward(W, O_tr)[5]
print('median pre-clip action on matched states  (train | target):')
print('  train :', np.round(np.median(out_tr, 0), 2))
print('  target:', np.round(np.median(out_tg, 0), 2))
print('  a7>0 fraction: train', (out_tr[:, 7] > 0).mean().round(2), ' target', (out_tg[:, 7] > 0).mean().round(2))
print('mean obs difference target - train on matched states, in normalised units, per field (mean | mean abs):')
xd = normalize(O_tg) - normalize(O_tr)
for k, s in OBS_FIELDS.items():
    print(f'  {k:18s} {np.round(xd[:, s].mean(0), 2)} | {np.abs(xd[:, s]).mean():.2f}')

print('\nswap one group from the matched TRAIN state into the TARGET state: resulting a7 median, fraction a7>0, mean |arm action diff to train|')
def report(name, O):
    o = policy_forward(W, O)[5]
    print(f'  {name:26s} a7 med {np.median(o[:, 7]):+.2f}  frac>0 {(o[:, 7] > 0).mean():.2f}   arm |diff to train| {np.abs(np.clip(o[:, :7], -1, 1) - np.clip(out_tr[:, :7], -1, 1)).mean():.3f}')
report('(target as is)', O_tg); report('(train as is)', O_tr)
for k, s in OBS_FIELDS.items():
    O = O_tg.copy(); O[:, s] = O_tr[:, s]; report('swap ' + k, O)
for name, groups in dict(joint_vel_acc=['joint_vel', 'joint_acc'], gripper_both=['gripper_qpos', 'gripper_qvel'],
                         vel_acc_gripper=['joint_vel', 'joint_acc', 'gripper_qpos', 'gripper_qvel']).items():
    O = O_tg.copy()
    for k in groups: O[:, OBS_FIELDS[k]] = O_tr[:, OBS_FIELDS[k]]
    report('swap ' + name, O)
for c in (0.71, 0.5):
    O = O_tg.copy(); O[:, JV] = O[:, JV] / c; report(f'joint_vel / {c}', O)
    O = O_tg.copy(); O[:, JV] = O[:, JV] / c; O[:, JA] = O[:, JA] / c ** 2; report(f'vel/{c}, acc/{c}^2', O)
```