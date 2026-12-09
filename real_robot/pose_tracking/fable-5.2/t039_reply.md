HYPOTHESIS: Two causes: (1) the policy's velocity feedback (joint target shifts of up to 0.45 rad per rad/s) has a loop gain well above 1 at the oscillation frequency once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

With a second-order joint response fitted to the training data, the training-side loop now reproduces the recordings: 94 of 100 successes against 94 recorded, the same outcome in 98 of 100 rollouts, a wrist roll action std of 0.018 against about 0.021, and 18 hold-gate latches against 19. The fit also shows why the first version was wrong: the simulated shoulder pitch is a lightly damped resonance near 1.7 Hz, so it strongly attenuates the 4.6 Hz content. This gives me a credible training-side test, while the robot-side loop stays a pessimistic one. Next I will compare the candidates in both, over the same 100 goals: the original, velocity scaling at 0.1 alone, body routing alone, the combination at velocity scale 0.1 and 0, and two alternatives for the oscillation that are different in kind, namely averaging the velocity reading over the six history frames (which keeps slow velocity feedback but smooths fast changes) and scaling only the joint velocity or only the tip velocity columns.

```python
def edit_vel_average(Wd, s=1.0):
    """Alternative C: every velocity input is read as the mean over the 6 history frames (same response to a constant velocity)."""
    W2 = {k: v.copy() for k, v in Wd.items()}
    for off in list(range(7, 13)) + [20, 21, 22]:
        cols = [12 + 23*h + off for h in range(6)]
        W2['W0'][:, cols] = s*Wd['W0'][:, cols].sum(1, keepdims=True)/6.0
    return W2
QD_COLS = np.concatenate([fidx(h, 'qd')[:6] for h in range(6)]); TV_COLS = np.concatenate([fidx(h, 'tv') for h in range(6)])
ALT = [('original', Wn),
       ('A  vel x0.1', scale_cols(Wn, VEL_COLS, 0.1)),
       ('A  vel x0.25', scale_cols(Wn, VEL_COLS, 0.25)),
       ('A1 joint-vel only x0.1', scale_cols(Wn, QD_COLS, 0.1)),
       ('A2 tip-vel only x0.1', scale_cols(Wn, TV_COLS, 0.1)),
       ('C  vel frame-average', edit_vel_average(Wn, 1.0)),
       ('C2 frame-average x0.5', edit_vel_average(Wn, 0.5)),
       ('B  route 0.8 only', edit_body_route(Wn, 0.8, 0.8)),
       ('A+B vel x0.1 + route 0.8', edit_combo(Wn, 0.1, 0.8)),
       ('A+B vel x0 + route 0.8', edit_combo(Wn, 0.0, 0.8)),
       ('C2+B avg x0.5 + route 0.8', edit_body_route(edit_vel_average(Wn, 0.5), 0.8, 0.8))]
print(f'{"candidate":28s} | TRAINING-side model (fitted, reproduces 94/100)          | ROBOT-side model (pessimistic), ideal shoulder        | with sh1 play')
t0 = time.time(); CMP = {}
for name, Wv in ALT:
    a = sim_train_batch2(Wv, TGT_tr, Q0_tr, AH0_tr, F1_tr); b = sim_target_batch(Wv, TGT_tr, Q0_tr, AH0_tr); c = sim_target_batch(Wv, TGT_tr, Q0_tr, AH0_tr, play=(0, 0.012, 0, 0, 0, 0))
    CMP[name] = (a['ok'], b['ok'], c['ok'])
    f = lambda r: f'succ {r["ok"].sum():3d} d50 {np.median(r["dfin"]):.3f} osc {(r["vmax"] > 0.2).sum():3d} far {(r["dmax"] > 0.05).sum():3d} latch {r["latched"].sum():3d}'
    print(f'{name:28s} | {f(a)} | {f(b)} | {f(c)}')
print('time %.0f s' % (time.time() - t0))
```