HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); closing and releasing lag the arm's schedule by 10–16 steps, and the longer-lasting finger motion also perturbs the arm's approach through the arm's dependence on finger velocity.

The input test shows the arm does read finger velocity: replacing the target finger velocity with the training value at the same step halves the arm-action gap on joints 0 and 4 (0.121 → 0.046, 0.087 → 0.055). But multiplying the target finger velocity by 3.33 makes the gap much larger (0.51 and 0.61), because target fingers move for 3.3x longer; scaling the reading up would multiply the time-integrated disturbance by about 3.3 instead of restoring it. So a plain recalibration of the gripper_qvel input is not a good fix for the arm pathway, and I will keep it only as a rejected alternative with these numbers. Next I want to know how systematic the approach misalignment is and how much each factor contributes to target grasp failures: for all 20 matched pairs I will compare the hand position relative to the carton at the firm close and at lift onset, the finger opening there, and the outcome. If misalignment is small in most failures and the opening deficit is the common factor, the gripper read-out fix is sufficient; if misalignment is large in many, I need to address the arm's reading of the fingers too.

```python
def lift_onset(Z, tc):
    """first step >= tc where joint-1 command is negative for 3 consecutive steps (arm switches to lifting)"""
    out = np.full(len(tc), -1)
    for e in range(len(tc)):
        if tc[e] < 0: continue
        out[e] = first_run(Z[e, :, 1] < 0, max(tc[e] - 5, 0), 3)
    return out
tl_tr = lift_onset(Z_tr, tc_tr); tl_tg = lift_onset(Z_tg, tc_tg)
print('train: lift onset minus firm close: median', np.median((tl_tr - tc_tr)[tc_tr > 0]), ' 10-90 pct', np.percentile((tl_tr - tc_tr)[tc_tr > 0], [10, 90]))

print('\nseed | x_carton | TRAIN: tc, lift, width@tc, width@lift, rel(x,y,z)@lift cm, grasp width | TARGET: tc, lift, width@tc, width@lift, rel(x,y,z)@lift | target grasp? success?')
for j in range(20):
    i = idx_tr[j]
    a = O_tr[i, tl_tr[i]]; b = O_tg[j, tl_tg[j]]
    g = tr['phase_first_step'][i, 1]
    wg = finger_width(O_tr[i, min(g + 5, 499)]) * 1000 if g > 0 else np.nan
    print(f'{seeds_t[j]:3d} | {O_tr[i,0,7]:+.3f} | {tc_tr[i]:3d} {tl_tr[i]:3d} {w_tc_tr[i]:5.1f} {finger_width(a)*1000:5.1f} ({a[0]*100:+5.1f},{a[1]*100:+5.1f},{a[2]*100:+5.1f}) {wg:5.1f}'
          f' | {tc_tg[j]:3d} {tl_tg[j]:3d} {w_tc_tg[j]:5.1f} {finger_width(b)*1000:5.1f} ({b[0]*100:+5.1f},{b[1]*100:+5.1f},{b[2]*100:+5.1f})'
          f' | grasp {"Y" if tg["phase_first_step"][j,1] > 0 else "n"} lift {"Y" if tg["phase_first_step"][j,2] > 0 else "n"} place {"Y" if tg["phase_first_step"][j,4] > 0 else "n"} {"S" if tg["success"][j] else "F"}')

# training: distribution of grasped width and of rel position at lift onset in successful episodes
okg = (tr['phase_first_step'][:, 1] > 0) & tr['success']
wg_all = np.array([finger_width(O_tr[e, min(tr['phase_first_step'][e, 1] + 5, 499)]) * 1000 for e in np.where(okg)[0]])
print('\ntrain grasped opening (mm) percentiles 0/5/25/50/75/95/100:', np.percentile(wg_all, [0, 5, 25, 50, 75, 95, 100]).round(1))
rel_l = np.array([O_tr[e, tl_tr[e], 0:3] * 100 for e in np.where(okg)[0]])
print('train rel(x,y,z) at lift onset cm: mean', rel_l.mean(0).round(2), ' std', rel_l.std(0).round(2), ' 5-95 pct x', np.percentile(rel_l[:, 0], [5, 95]).round(2))
```