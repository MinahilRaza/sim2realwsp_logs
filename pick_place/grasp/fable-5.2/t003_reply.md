HYPOTHESIS: The gripper actuation differs in the target environment (the fingers respond differently to the same gripper command), which is the first quantity to diverge after identical initial states and identical first actions.

The matched comparison shows identical initial observations, and after the first (identical) action the only fields that differ at step 1 are gripper_qpos (0.0007 m) and gripper_qvel (0.016 m/s); joint positions are still identical to 5 decimals and only diverge afterwards, presumably as a consequence. The recorded actions equal the policy output exactly, so there is no action noise or hidden action transform visible at the policy output. I will now look at the finger trajectories in detail: per-step finger position and velocity against the gripper command in both environments for a matched pair, plus the relation between command and finger velocity across all data. If the fingers move slower, with a different range, or in the opposite direction in target, that confirms a gripper actuation change; if the fingers behave the same and only the arm differs, the hypothesis is wrong.

```python
gq = OBS_FIELDS['gripper_qpos']; gv = OBS_FIELDS['gripper_qvel']
for j in [0, 2]:   # seed 0 (target failure), seed 2 (target success)
    i = idx_tr[j]
    print(f'\n=== seed {seeds_t[j]}: step | a7 train, qpos train (2), qvel train (2) || a7 target, qpos target (2), qvel target (2)')
    for t in list(range(0, 16)) + [20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 200, 300, 499]:
        print(f'{t:4d} | {A_tr[i, t, 7]:+.3f} {O_tr[i, t, gq]} {O_tr[i, t, gv]} || {A_tg[j, t, 7]:+.3f} {O_tg[j, t, gq]} {O_tg[j, t, gv]}')

# ranges of finger positions in both envs
print('\ngripper_qpos range train :', O_tr[:, :, gq].min((0, 1)), O_tr[:, :, gq].max((0, 1)))
print('gripper_qpos range target:', O_tg[:, :, gq].min((0, 1)), O_tg[:, :, gq].max((0, 1)))
print('gripper_qvel range train :', O_tr[:, :, gv].min((0, 1)), O_tr[:, :, gv].max((0, 1)))
print('gripper_qvel range target:', O_tg[:, :, gv].min((0, 1)), O_tg[:, :, gv].max((0, 1)))
```