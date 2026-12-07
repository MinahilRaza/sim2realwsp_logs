HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50; handle progress is driven by the saturated joint 1 while the unsaturated joints 0, 2 and 3 deliver only 60% of their training force, so at equal joint-1 position the handle is 0.07-0.25 rad behind training, and in door rotations that already need the most joint-1 travel it has not reached about 1.03 rad when joint 1 arrives at 0.7 rad, after which the policy's schedule backs off and the handle locks.

The per-episode comparison quantifies the gap that has to be closed. At joint 1 = 0.7 rad the handle is at 1.03-1.24 in training and 0.91-1.00 in target for the failing episodes, and at 1.43-1.57 against 1.03-1.44 for the successes; the lowest training success and the lowest target success both sit at 1.03, so that is the level to reach. The failing episodes need 4-20% more handle progress per unit of joint-1 travel (episode 14 needs the most), and restoring their training efficiency would need 7-23%. The fixed-load estimates are 18-28% for rows 0-3 at 1.539 and 20-32% at 1.667, so both cover the need on paper, with a thin margin for episodes 14 and 4, and I should expect the real gain to be smaller because reaction loads rise when the arm pushes harder. Since rows 0-3 are scaled precisely because those joints are force-limited under load, the stiffness ratio 1.667 is the consistent value for them, provided the delayed loops tolerate it. I will now run both row-0-3 variants through the loop model in all four phases, with the wrist velocity reading set to the reciprocal of the scale.

```python
F2 = make_edit4(loaded(S154, (0, 1, 2, 3)), {4: 1 / S154, 6: 1 / S154})
F3 = make_edit4(loaded(S53, (0, 1, 2, 3)), {4: 1 / S53, 6: 1 / S53})
print('TARGET plant, delay 2 (linearised free-arm loop)')
for name, Wd in (('original', W), ('F2 rows 0-3 x1.539, wrist read x0.65', F2), ('F3 rows 0-3 x1.667, wrist read x0.60', F3)):
    for lab, S in (('approach', S_app_tg), ('turn', S_turn_tg), ('pull', S_pull_tg), ('hold', S_hold_tg)):
        print(f'{name if lab == "approach" else "":38s} {lab:8s}:', mode_table(Wd, S, PL_TG, 2))
# approach states from the TRAINING rollouts as a second, larger sample of door placements (target plant, delay 2)
S_app_tr2 = pick(tr, 100, approach, 200)
print('\napproach states from 100 training rollouts, target plant, delay 2')
for name, Wd in (('original', W), ('F2', F2), ('F3', F3)):
    print(f'{name:10s}', mode_table(Wd, S_app_tr2, PL_TG, 2))
print('\nDelivered force at stall states: F2', delivered(F2, stall, 30.0).mean(0).round(2), ' F3', delivered(F3, stall, 30.0).mean(0).round(2))
print('Mean clipped command, target turn states: orig', np.clip(policy_forward(W, O_tg_turn)[-1][:, :7], -1, 1).mean(0).round(2), '\n   F2', np.clip(policy_forward(F2, O_tg_turn)[-1][:, :7], -1, 1).mean(0).round(2), '\n   F3', np.clip(policy_forward(F3, O_tg_turn)[-1][:, :7], -1, 1).mean(0).round(2))
```