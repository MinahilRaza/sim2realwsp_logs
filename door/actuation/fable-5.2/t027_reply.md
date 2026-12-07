HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50; with only 60% of the training force on the unsaturated load-carrying joints the gripper slides along the handle instead of pushing it, the posture reaches the end of the policy's posture schedule while the handle is still near 1.09 rad, and it ends in a friction-locked stall; the delay additionally leaves the wrist velocity loops (joints 4 and 6) marginal and limits how much gain the slower position loops tolerate.

The restricted look-ahead does not earn its place: it improves the position-type root only slightly (90th percentile 1.00/1.04 to 0.98/1.02 at 0.1 s) while raising the share of approach states with an unstable velocity-type mode from 12% to 30%. So I drop the look-ahead and will report it as a tested alternative that the loop analysis does not support. The remaining concern with the load-joint gain is the slow position-type mode, which sits above 0.97 in about 30% of sampled states against 2-12% for the original, and is carried mainly by joint 2 together with the wrist joints 4 and 6. Since that mode grows with output gain, I will check how it depends on the size of the scale by trying three physically meaningful values: 1.27 (which equalises free-space speed per unit command with training), 1.54 (which equalises the first-step response), and 1.667 (which equalises static force). I will also check the variant that leaves row 2 unscaled, since joint 2 carries most of that mode.

```python
def loaded(s, rows=(0, 1, 2, 3, 5)): return {r: s for r in rows}
variants = [('original', make_edit4()),
            ('rows 0,1,2,3,5 x1.27 + wrist vel x0.6', make_edit4(loaded(1.27), WR)),
            ('rows 0,1,2,3,5 x1.54 + wrist vel x0.6', make_edit4(loaded(1.54), WR)),
            ('rows 0,1,2,3,5 x1.667 + wrist vel x0.6', make_edit4(loaded(S53), WR)),
            ('rows 0,1,3,5 x1.667 + wrist vel x0.6', make_edit4(loaded(S53, (0, 1, 3, 5)), WR))]
print('TARGET plant, delay 2 (linearised free-arm loop)')
for name, Wd in variants:
    print(f'{name:40s} approach:', mode_table(Wd, S_app_tg, PL_TG, 2))
    print(f'{"":40s} turn    :', mode_table(Wd, S_turn_tg, PL_TG, 2))
print('\nDelivered force, turn phase (target recorded states), ratio to training for joints 0,1,2,3,5; and at stall states')
for name, Wd in variants:
    f = delivered(Wd, O_tg_turn, 30.0).mean(0); fs = delivered(Wd, stall, 30.0).mean(0)
    print(f'{name:40s} turn ratio {(f / ref)[[0, 1, 2, 3, 5]].round(2)}  stall {fs.round(2)}')
```