HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50; with only 60% of the training force and holding stiffness on the unsaturated load-carrying joints the gripper slides and twists on the handle instead of pushing it, the posture reaches the end of the policy's posture schedule while the handle is still near 1.09 rad, and it ends in a friction-locked stall; the delay additionally leaves the wrist velocity loops marginal and limits how much gain can be restored.

The scale comparison shows that clipping makes the delivered force almost insensitive to the exact factor above about 1.5: joints 0, 2 and 5 reach 0.81, 0.92 and 0.74 of training at 1.54 against 0.82, 0.93 and 0.75 at 1.667, while 1.27 gives noticeably less (0.75, 0.87, 0.70). Stability moves the other way in the approach phase, where the free-arm model is valid: the share of states with an unstable position-type mode is 3%, 6% and 14% for the three factors. So 1.54, the ratio of the one-step joint responses (0.0878/0.0570), gives nearly all the force with a better margin, and it also gives training-like loaded speeds (0.061 against 0.055 rad/s for a 0.7 command against a load of 0.9). One point is still open: joint 4 does carry a sustained command late in the task (about -0.34 while the door swings and -0.47 at the stall, where it corresponds to a 0.023 rad twist of the forearm roll under load), so leaving it at 60% stiffness may contribute to the hand twisting on the handle. I will test including row 4 (with its velocity reading reduced so its velocity-loop gain does not rise), compare wrist reading factors of 1, 0.81 (the gain-margin ratio) and 0.6, and extend the loop check to pull and hold states.

```python
S154 = PL_TR['B'] / PL_TG['B']
print('one-step response ratio B_train/B_target = %.4f ; stiffness ratio = %.4f' % (S154, 50 / 30))
pulling = lambda O: (O[..., 6] > 0.1) & (O[..., 6] < 0.3)
holding = lambda O: (O[..., 6] > 0.3)
S_pull_tg, S_hold_tg = pick(tg, 20, pulling, 80), pick(tg, 20, holding, 80)

variants = [('original', make_edit4()),
            ('A: rows 0,1,2,3,5 x1.54 (wrist read x1)', make_edit4(loaded(S154))),
            ('B: rows 0,1,2,3,5 x1.54, wrist read x0.81', make_edit4(loaded(S154), {4: 0.81, 6: 0.81})),
            ('C: rows 0,1,2,3,5 x1.54, wrist read x0.6', make_edit4(loaded(S154), {4: 0.6, 6: 0.6})),
            ('D: rows 0-5 x1.54, wrist read x0.6', make_edit4(loaded(S154, (0, 1, 2, 3, 4, 5)), {4: 0.6, 6: 0.6})),
            ('E: all 7 rows x1.54, wrist read x0.6', make_edit4(loaded(S154, range(7)), {4: 0.6, 6: 0.6}))]
print('TARGET plant, delay 2 (linearised free-arm loop)')
for name, Wd in variants:
    for lab, S in (('approach', S_app_tg), ('turn', S_turn_tg), ('pull', S_pull_tg), ('hold', S_hold_tg)):
        print(f'{name if lab == "approach" else "":42s} {lab:8s}:', mode_table(Wd, S, PL_TG, 2))
print('\nDelivered force at stall states (accel units), a0..a6')
print(f'{"same state in training env":42s}', delivered(W, stall, 50.0).mean(0).round(2))
for name, Wd in variants:
    print(f'{name:42s}', delivered(Wd, stall, 30.0).mean(0).round(2))
print('q4, q6 at stall (mean over failures, t>=300):', stall[:, [18, 20]].mean(0).round(3), ' training at handle~1.05:', np.mean([state_at_handle(tr, e, 1.05)[1][[18, 20]] for e in fail_tg], 0).round(3))
```