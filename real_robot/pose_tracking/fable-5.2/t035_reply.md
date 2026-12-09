HYPOTHESIS: Two causes: (1) the policy's velocity feedback (joint target shifts of up to 0.45 rad per rad/s) has a loop gain well above 1 at the oscillation frequency once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The training-side model does not reproduce the recorded outcome: it gives 38 of 100 successes against 94 recorded, with a tail fingertip speed of 0.14 m/s where the recordings show 0.03-0.04. It errs in the same direction as the robot-side model, too much fast oscillation. The reason is visible in the fit: the 25-30 ms lag I estimated equals damping over stiffness of the simulated joints (4/200 and 4/150), which is only the ramp-following lag and says nothing about how strongly the link inertia attenuates fast commands. So both of my closed loops are pessimistic about oscillation, and I will not use their success counts as predictions. They remain useful in one direction: an edit that is quiet in a model that oscillates more readily than reality is strong evidence of stability. Next I will check the second edit dynamically, since routing the body command back into the inputs adds an internal loop: I will measure the loop gain of that path from the linearisation and run the combined edit (velocity columns scaled by 0.1 plus body routing at 0.8) in the pessimistic robot-side loop for the four goals, reporting whether it settles, the hold error, and whether the hold gate latches.

```python
def edit_combo(Wd, s_vel=0.1, kappa=0.8, lags=range(10)):
    return scale_cols(edit_body_route(Wd, kappa, kappa, lags), VEL_COLS, s_vel)

# internal loop gain of the routed path at static hold points: d(a6)/d(virtual pitch) * 0.18*kappa, same for roll
print('Internal loop of the body routing (original weights): change of body outputs per unit of their own routed value (kappa = 1)')
for k in [0, 1, 2, 3, 4, 8]:
    Jp = FP[k]['J']
    gp = (Jp[6, 9] + Jp[6, 6])*0.18; gr = (Jp[7, 10] - Jp[7, 7])*0.20
    gpr = (Jp[7, 9] + Jp[7, 6])*0.18; grp = (Jp[6, 10] - Jp[6, 7])*0.20
    arm_p = np.abs(HALF*(Jp[:6, 9] + Jp[:6, 6])*0.18).max(); arm_r = np.abs(HALF*(Jp[:6, 10] - Jp[:6, 7])*0.20).max()
    print(f'  goal k={k}: pitch->pitch {gp:+.2f}  roll->roll {gr:+.2f}  pitch->roll {gpr:+.2f}  roll->pitch {grp:+.2f} | max arm target shift per unit command: pitch {arm_p:.3f} rad, roll {arm_r:.3f} rad')

print('\nPessimistic robot-side loop, 4 goals from recorded initial states (ideal shoulder / with sh1 play). Last 1 s of 8 s.')
cands = [('original', Wn), ('vel x0.1', scale_cols(Wn, VEL_COLS, 0.1)), ('route 0.8 only', edit_body_route(Wn, 0.8, 0.8)),
         ('vel x0.1 + route 0.65', edit_combo(Wn, 0.1, 0.65)), ('vel x0.1 + route 0.8', edit_combo(Wn, 0.1, 0.8)), ('vel x0.1 + route 1.0', edit_combo(Wn, 0.1, 1.0)),
         ('vel x0.25 + route 0.8', edit_combo(Wn, 0.25, 0.8)), ('vel x0 + route 0.8', edit_combo(Wn, 0.0, 0.8))]
for name, Wv in cands:
    for pname, play in [('ideal', (0,)*6), ('play ', (0, 0.012, 0, 0, 0, 0))]:
        res = [(k, tail_metrics(sim_target(Wv, **start_from_log(k), play=play))) for k in [0, 1, 2, 3]]
        line = '  '.join(f'g{int(T["goal_id"][k])}: d {m["dmean"]:.3f}/{m["dmax"]:.3f} v {m["vmax"]:.2f} {"OK" if m["ok"] else "--"}{"H" if m["held"] > 0.5 else " "}' for k, m in res)
        print(f'{name:24s} {pname} | {line}')
```