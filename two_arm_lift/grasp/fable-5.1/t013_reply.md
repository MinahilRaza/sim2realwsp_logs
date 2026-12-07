HYPOTHESIS: The network lifts when robot0's finger velocity drops (fingers stopped = closed on handle); the target's slower gripper changes the finger velocity profile so this cue fires before contact, but the measured closing velocities differ less than expected (−0.029 vs −0.033), so I must check the velocity profile step by step before relying on a velocity-rescaling fix.

The scan confirms a strong monotone dependence of the lift command on robot0's finger velocity (robot0 lift projection 2.23 at 0 → 1.17 at −0.07 → 0.29 at −0.12; robot0 joint-1 action changes sign near −0.05 m/s), while the gripper commands barely change. But the average closing velocity in the target is only 13% lower in my window, inconsistent with the ~0.55× position increments, so the relation between qvel and the position increments may be nonlinear (e.g. bursty motion within the control step). I now print the raw per-step finger position, velocity and the policy's joint-1/lift output for matched episodes (seeds 65, 72) through the closing phase in both environments, to see exactly which part of the velocity profile triggers the lift and how it differs in the target.

```python
for s in [65, 72, 79]:
    j=list(seeds_tg).index(s)
    print(f'seed {s}: step | TRAIN q qvel lp_r0 a1 a0grip | TARGET q qvel lp_r0 a1 a0grip  (lp_r0=lift proj robot0, a1=joint1 action r0)')
    a_tr=act(W,tr['obs'][s]); a_tg=act(W,tg['obs'][j]); lp_tr=lift_proj(a_tr); lp_tg=lift_proj(a_tg)
    for t in range(int(T_tr.close0[s])-4, int(T_tr.close0[s])+22):
        o=tr['obs'][s]; ot=tg['obs'][j]
        print(f"{t:4d} | {fld(o,'robot0_gripper_qpos')[t,0]:.4f} {fld(o,'robot0_gripper_qvel')[t,0]:7.4f} {lp_tr[t,0]:6.2f} {a_tr[t,1]:5.2f} {a_tr[t,7]:5.2f} | {fld(ot,'robot0_gripper_qpos')[t,0]:.4f} {fld(ot,'robot0_gripper_qvel')[t,0]:7.4f} {lp_tg[t,0]:6.2f} {a_tg[t,1]:5.2f} {a_tg[t,7]:5.2f}   eefz {fld(o,'robot0_eef_pos')[t,2]:.3f} {fld(ot,'robot0_eef_pos')[t,2]:.3f}")
```