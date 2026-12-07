HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50; handle progress is driven by the saturated joint 1 while the unsaturated joints 0, 2 and 3 deliver only 60% of their training force, so in door rotations that need the most joint-1 travel the handle has not reached about 1.03 rad when joint 1 arrives at 0.7 rad, after which the policy's schedule backs off and the handle locks near 1.09 rad; the delay leaves the wrist velocity loops marginal, which limits where gain can be restored.

The two row-0-3 variants are almost the same in what they deliver, because clipping absorbs the extra scale: mean clipped commands in the target turn states are 0.91, 0.80 and 0.93 on joints 0, 2 and 3 at 1.539 against 0.93, 0.81 and 0.94 at 1.667 (0.72, 0.68, 0.87 originally). The loop model slightly prefers 1.539, with 4-9% of approach states showing an unstable velocity-type mode against 6-15%, and both are below the recorded target in the turn, pull and hold phases. So I choose rows 0, 1, 2 and 3 scaled by the one-step response ratio 1.539 with the wrist velocity readings scaled by its reciprocal 0.65. For the comparison of alternatives I still need the same fixed-load progress estimate for the two fundamentally different fixes I considered: a plain 50/30 gain on all seven arm rows, and the 0.1 s position look-ahead without any gain. I will compute those for the failing episodes together with the loop numbers side by side, and then save the chosen edit in the following run.

```python
alts = {'chosen: rows 0-3 x1.539 + wrist read x0.65': F2,
        'alt A: all 7 arm rows x1.667': make_edit(s=S53),
        'alt B: look-ahead 0.1 s (all joints), no gain': make_edit(tau=0.1),
        'alt C: rows 0-3 x1.539 only (no wrist change)': make_edit4(loaded(S154, (0, 1, 2, 3)))}
rows = []
for nm, Wd in alts.items():
    g = []; ph = []
    for e in fail_tg:
        t0, _, _, _ = eff_window(W, e, 0.3, 0.8); t1, _, _, _ = eff_window(Wd, e, 0.3, 0.8)
        g.append(t1 / t0); ph.append(0.3 + (handle_at_q1(tg, e, 0.7) - 0.3) * t1 / t0)
    gs = [eff_window(Wd, e, 0.3, 0.8)[0] / eff_window(W, e, 0.3, 0.8)[0] for e in succ_tg]
    rows.append(dict(edit=nm, fail_gain_mean=np.mean(g), fail_gain_min=np.min(g), fail_pred_handle_at_q1_0p7_min=np.min(ph), n_fail_above_1p03=int((np.array(ph) >= 1.03).sum()), succ_gain_mean=np.mean(gs)))
print(pd.DataFrame(rows).round(3).to_string(index=False))
print('\nloop model, target plant, delay 2')
for nm, Wd in alts.items():
    print(f'{nm:46s} approach:', mode_table(Wd, S_app_tg, PL_TG, 2)); print(f'{"":46s} turn    :', mode_table(Wd, S_turn_tg, PL_TG, 2))
print('\nloop model, TRAIN plant, delay 0 (predicted side effect in the training environment)')
for nm, Wd in (('original', W), ('chosen', F2)):
    print(f'{nm:10s} approach:', mode_table(Wd, S_app_tr, PL_TR, 0)); print(f'{"":10s} turn    :', mode_table(Wd, S_turn_tr, PL_TR, 0))
```