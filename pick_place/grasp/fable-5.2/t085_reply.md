HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers are still 15-25 mm too wide when the arm starts its timed lift (no grasp, carton tipped) and the release finishes ~13 steps late (carton carried past the compartment edge).

The comparison separates the candidates clearly. With the slow gripper the original leaves a median 13.8 mm gap to the grasp opening at arm reversal (only 13% within 5 mm), whereas the training coordination with the fast gripper is 0 mm gap and 83% within 5 mm. Rescaling the gripper-velocity input by 3.1 does nothing (gap 14.1 mm), so the failure is not a misreading of finger speed but a timing problem. A closing offset of +0.7 in the approach brings the gap to 1.9 mm (69% within 5 mm, 87% within 10 mm) with first contact at 7.5 steps before reversal (training reference 6.0), and +0.9 closes too early (first contact 11 steps, 44% earlier than 12). Arm actions before reversal are essentially unchanged by all of these. Next I evaluate the release side: how far each kappa, gated on the carry-progress units, advances the open command (needed ~13 steps), whether it causes open commands early in the hold or just after reversal, and how it compares with the phase-unit version from run 80.

```python
P = {}
P['approach+0.7 only'] = edit_approach(W0d, 0.7)
for kp in [1.5, 2.0, 2.5, 3.0]:
    P['app0.7 + progress k%.1f' % kp] = edit_release_progress(edit_approach(W0d, 0.7), kp)
P['combined A-units d0.7 k2.5'] = edit_combined(W0d, 0.7, 2.5)
P['bias +0.7 (ungated)'] = edit_bias(W0d, 0.7)
for nm_, Wd_ in P.items():
    print(nm_)
    release_eval(Wd_, nm_)
print()
for nm_, Wd_ in P.items():
    post_rev_check2(Wd_, D['tr'], eps_v, trev_v, gw_v, 'train states / ' + nm_[:22])
```