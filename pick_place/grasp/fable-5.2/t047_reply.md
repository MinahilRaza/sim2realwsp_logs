HYPOTHESIS: The target gripper actuates ~3.3x slower (finger command integrator step 0.06 instead of 0.2); the arm's lift is seeded by the onset of finger closing velocity and then self-reinforces through joint velocity, so it starts about 5 steps after the close command regardless of where the fingers are, which is only correct for the fast gripper.

The step-by-step attribution shows the chain clearly: when the fingers begin to move, grip_qvel contributes about -1.7 and -1.9 to a1+a3 in the first two steps in training (and -0.5 per step in the target, where finger speed is -40 mm/s instead of -120 mm/s), a3 collapses, and from there joint_vel feedback (-1 to -4 per step) completes the reversal. So the policy uses "fingers are moving" as its cue to lift, timed for a gripper that arrives 4-5 steps later. The target episodes that held the carton waited 12-21 steps, so there must be states where this cue does not immediately tip the arm over. I will look at two of those (seeds 1 and 5) with the same step-by-step attribution to see what the arm did while waiting and what finally started the lift. If the reversal there is seeded by finger position or by the carton being touched rather than finger velocity, that points to a second, position-based trigger I could rely on.

```python
for seed, t0, t1 in [(1, 93, 112), (5, 74, 96)]:
    df = stepwise(tg, seed, t0, t1)
    e = int(np.where(tg['seed'] == seed)[0][0]); o = tg['obs'][e]
    df['eefz'] = 1000*o[t0:t1, 51]; df['rz'] = 1000*o[t0:t1, 2]; df['milkz'] = 1000*o[t0:t1, 9]
    cols = ['t','a7','a1','a3','w','gv','eefz','rz','milkz','joint_vel','joint_acc','grip_qpos','grip_qvel','milk_to_e','joint_pos']
    print(f'=== seed {seed} TARGET (held; long lead) ==='); print(df[cols].round(2).to_string(index=False))
    etr = int(np.where(tr['seed'] == seed)[0][0]); otr = tr['obs'][etr]
    dft = stepwise(tr, seed, t0, t0 + 14); dft['eefz'] = 1000*otr[t0:t0+14, 51]; dft['rz'] = 1000*otr[t0:t0+14, 2]; dft['milkz'] = 1000*otr[t0:t0+14, 9]
    print(f'--- seed {seed} TRAIN ---'); print(dft[cols].round(2).to_string(index=False))
```