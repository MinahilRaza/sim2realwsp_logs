HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 84 confirms the diagnosis on the recorded target data: with the original policy the finger overlap behind the short lever is negative in every episode and every handle-angle bin (median -11 to -31 mm), so nothing is hooked. With V4 the predicted overlap is positive throughout: median 26-32 mm in the turn against 34-36 mm in training, and 38 mm in the pull against 36 mm. The lower tail is thinner than in training though (5th percentile 15-17 mm against 23-25 mm, minimum about 5 mm against 14 mm), because the realised shift in the turn is only -37 to -41 mm instead of -45 mm.

I suspect the cause is how the joint-injection matrix `A_v4` was averaged: it used all near-handle states, and those are dominated by the hold phase (about 12,500 hold states against 2,900 turn states), which is the phase that matters least. Before deciding whether a phase-balanced average is justified, I need to see exactly how `A_v4` and the realised shift were computed, so this run prints those sources and the state counts behind the average. If the hold phase does dominate the average, a re-weighting toward approach, turn and pull is a principled refinement worth one comparison; if not, V4 stands as is.

```python
for fn_ in (build_A, G_from_A, build_general, realised, phase_masks, best_right_inverse):
    try:
        print(inspect.getsource(fn_)[:2300])
    except Exception as ex:
        print('no source for', fn_, ex)
    print('-----')
for nm in ('O_s', 'h_s', 'd_s', 'l_s', 'Jm_s', 'Jp_s', 'O_big', 'd_big', 'l_big'):
    print(nm, globals()[nm].shape, end=' | ')
print()
q_s = O_s[:, 13]
print('O_s phase counts: approach(q<0.1,h<0.05)', int(((np.abs(q_s) < 0.1) & (h_s < 0.05)).sum()), '| turn(q>=0.1,h<0.05)', int(((q_s >= 0.1) & (h_s < 0.05)).sum()),
      '| pull(0.05<=h<0.3)', int(((h_s >= 0.05) & (h_s < 0.3)).sum()), '| hold(h>=0.3)', int((h_s >= 0.3).sum()))
```