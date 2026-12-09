HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the pose the policy commands, which never happens with the body frozen.

The graded test confirms the anticipation reading. Moving the body pose inputs from nominal toward the commanded pose shrinks the hold error steadily (for goal 2: 0.044, 0.026, 0.013 m at fractions 0, 0.5, 1) and it rises again past the commanded pose (0.018 m at 1.5), so the minimum sits near the full commanded pose for most goals. Pitch carries most of it (pitch alone gives 0.004-0.032 m), roll matters for goals with a large roll command (goal at index 9: 0.014 m with roll alone), and height does almost nothing. That gives a concrete candidate for the second cause, which I will come back to. The first cause is the main failure and needs a way to test edits dynamically, so next I will characterise the real arm's response to sent commands. I will check the step test curve against a simple model (dead time, then a smooth move lasting the commanded duration) and reload the robot logs compactly, to see if the measured joint motion can be predicted from the logged sent commands.

```python
lat = pd.read_csv('/data/robot_checks/arm_latency.csv')
def smooth(u):  # cubic with zero end velocities
    u = np.clip(u, 0, 1); return u*u*(3 - 2*u)
def minjerk(u):
    u = np.clip(u, 0, 1); return u**3*(10 - 15*u + 6*u*u)
print('Step test: mean step fraction at times after the command, vs models (dead time d, then profile over duration D)')
for D in [0.1, 0.2]:
    g = lat[lat.duration == D]
    tb = np.arange(0.0, 0.32, 0.02)
    meas = [g[(g.t_rel_s >= t - 0.006) & (g.t_rel_s < t + 0.006)].step_fraction.mean() for t in tb]
    print(f'D={D}  t      :', np.round(tb, 2))
    print('      measured:', np.round(meas, 2))
    for d in [0.02, 0.03, 0.04]:
        print(f'      cubic d={d}:', np.round(smooth((tb - d)/D), 2), ' rms', np.sqrt(np.nanmean((smooth((tb - d)/D) - np.array(meas))**2)).round(3))
    print(f'      linear d=0.03:', np.round(np.clip((tb - 0.03)/D, 0, 1), 2), ' rms', np.sqrt(np.nanmean((np.clip((tb - 0.03)/D, 0, 1) - np.array(meas))**2)).round(3))
    print(f'      minjerk d=0.02:', np.round(minjerk((tb - 0.02)/D), 2), ' rms', np.sqrt(np.nanmean((minjerk((tb - 0.02)/D) - np.array(meas))**2)).round(3))

# compact reload of robot logs
files = sorted(glob.glob('/data/robot_logs/policy_debug_*.csv'))
def colset(nm, n): return [f'{nm}[{i}]' for i in range(n)]
use = (['t', 'loop_t', 'sent_arm_t', 'sent_arm_duration', 'hold_held', 'policy_ran', 'dist_tip_goal'] + colset('arm_q', 7) + colset('arm_qd', 7) + colset('policy_arm_des', 6)
       + colset('arm_ref_q', 6) + colset('arm_ref_v', 6) + colset('arm_ref_desired', 6) + colset('arm_ref_goal', 6) + colset('sent_arm', 6) + colset('current_target_b', 3))
LG = []
for k, f in enumerate(files):
    d = pd.read_csv(f, usecols=use, low_memory=False)
    n = int(LT[k])
    g = {c: pd.to_numeric(d[c], errors='coerce').values[:n].astype(float) for c in ['t', 'loop_t', 'sent_arm_t', 'hold_held']}
    for nm, m in [('arm_q', 7), ('arm_qd', 7), ('policy_arm_des', 6), ('arm_ref_q', 6), ('arm_ref_v', 6), ('arm_ref_desired', 6), ('arm_ref_goal', 6), ('sent_arm', 6), ('current_target_b', 3)]:
        g[nm] = d[colset(nm, m)].apply(pd.to_numeric, errors='coerce').values[:n].astype(float)
    LG.append(g); del d
gc.collect()
print('logs loaded:', len(LG), LG[1]['arm_q'].shape)
```