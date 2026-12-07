HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers are still 15-25 mm too wide when the arm starts its timed lift (no grasp, carton tipped) and the release finishes ~13 steps late (carton carried past the compartment edge).

The arrival analysis shows that finger opening alone does not explain which target grasps held: several failures (seeds 10, 22, 14, 9, 18) had the fingers at the training grasp opening within 0-6 steps of the reversal and still never registered a grasp. The cleaner separator is the lead, the number of steps of uninterrupted close command before the reversal: with a lead of 9 or more all 8 episodes held, and with 7 or less only 4 of 12 succeeded. That suggests the fingers must not just touch but already be squeezing when the hand starts to rise, and the command integrator needs several steps to build that. Before fixing the offset size I need to understand one clean counterexample in detail, so I will print the step-by-step trace around the reversal for seed 10 in both environments (opening, gripper command, hand and carton height, carton tilt, carton position in the gripper frame, grasp flag). If the trace shows the pads touching but the carton slipping out as the hand rises, the criterion to design for is the lead, not only the opening at reversal.

```python
def trace(dd, pf_, e, t0, t1, label, phases=None):
    o = dd['obs'][e]; w = dd['width'][e]; a7 = dd['PRE'][e, :, 7]
    q = o[:, 10:14]; tilt = np.degrees(np.arccos(np.clip(1 - 2*(q[:, 0]**2 + q[:, 1]**2), -1, 1)))
    print(label)
    print('   t   open  a7pre  eef_z  milk_z  tilt  m2e_x m2e_y m2e_z(mm)  milk_x  milk_y  eef_x  eef_y  qvel(mm/s) a1    a3   ph(reach,grasp,lift)')
    for t in range(t0, t1):
        ph = phases[e, t, :3].astype(int) if phases is not None else ''
        print(' %3d  %5.1f %+6.2f  %.3f  %.3f  %4.1f  %+5.0f %+5.0f %+5.0f     %+.3f  %+.3f  %+.3f %+.3f  %+6.1f  %+5.2f %+5.2f  %s'
              % (t, w[t], a7[t], o[t, 51], o[t, 9], tilt[t], o[t, 0]*1000, o[t, 1]*1000, o[t, 2]*1000, o[t, 7], o[t, 8], o[t, 49], o[t, 50], o[t, 62]*1000, dd['PRE'][e, t, 1], dd['PRE'][e, t, 3], ph))
e_tg = int(np.where(tgD['seed'] == 10)[0][0]); e_tr = int(np.where(trD['seed'] == 10)[0][0])
trace(tgD, pfs_tg, e_tg, 54, 84, 'TARGET seed 10 (reversal 63)', ztg['phases'])
trace(trD, pfs_tr, e_tr, 54, 76, 'TRAIN seed 10 (reversal 64)', ztr['phases'])
```