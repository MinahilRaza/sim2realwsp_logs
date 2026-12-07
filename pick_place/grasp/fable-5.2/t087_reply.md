HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers are still 15-25 mm too wide when the arm starts its timed lift (no grasp, carton tipped) and the release finishes ~13 steps late (carton carried past the compartment edge).

The slack result changes how I weigh the release side. In training the policy releases on the fly: the carton is only inside the compartment (2 cm margin) a median 5 steps before the release point (p10 1 step), still moving at 11 mm/step, and 10 steps earlier it is at the compartment edge (x 0.094, y 0.049). So releasing earlier than training is unforgiving, while releasing late is forgiving, because in the target recordings the hand slows to ~5 mm/step and hovers, and 6 of 8 carries still landed inside (x -0.01 to -0.05). The release advance must therefore not exceed the 13-step lag difference: kappa 2.0 (median 9 steps, p90 13 on training states) fits, while kappa 2.5-3.0 would release 1-4 steps before the training release point in 25% of episodes. Now I check the main risk of the approach offset: that the pre-closed fingers no longer fit over the carton when the fingertips pass its top. I will compute the simulated opening minus the grasp opening at the step the grip site passes the carton top, for the original with the fast gripper (reference) and the edits with the slow gripper.

```python
z0_all = D['tr']['obs'][:, 1, 9]
print('carton centre height at start: median %.4f (min %.4f max %.4f) -> top at about %.3f' % (np.median(z0_all), z0_all.min(), z0_all.max(), np.median(z0_all) + 0.08))
def top_clearance(Wd, label, s=S_TG, beta=B_TG, gamma=G_TG, c=0.012):
    Ws, A7s, ARMs = replay(Wd, D['tr'], eps_v, TMAX, s=s, beta=beta, gamma=gamma, w_floor=None)
    out = []
    for i, e in enumerate(eps_v):
        o = D['tr']['obs'][e]; trv = int(trev_v[i])
        dtop = o[:, 51] - (o[:, 9] + 0.08)
        # last step before reversal at which the grip site is still above the carton top (+c) -> crossing step
        above = np.where(dtop[:trv] > c)[0]
        tc = int(above[-1]) + 1 if len(above) else 0
        # horizontal offset of grip site from carton centre at crossing
        dxy = np.linalg.norm(o[tc, 49:51] - o[tc, 7:9])
        out.append(dict(k_top=trv - tc, w_top=Ws[i, tc], marg=Ws[i, tc] - gw_v[i], dxy=dxy*1000, wmin_before=Ws[i, :tc+1].min() - gw_v[i], depth=-dtop[trv]*1000))
    df = pd.DataFrame(out)
    print('%-30s k_top med %4.1f (p10 %4.1f p90 %4.1f) | opening at crossing: med %.1f p10 %.1f min %.1f | margin over grasp opening: med %.1f p10 %.1f min %.1f; share <8mm %.2f, <4mm %.2f | depth of site below top at reversal med %.0f mm | xy offset at crossing med %.0f mm'
          % (label, df.k_top.median(), df.k_top.quantile(.1), df.k_top.quantile(.9), df.w_top.median(), df.w_top.quantile(.1), df.w_top.min(), df.marg.median(), df.marg.quantile(.1), df.marg.min(),
             (df.marg < 8).mean(), (df.marg < 4).mean(), df.depth.median(), df.dxy.median()))
    return df
tc_ref = top_clearance(W0d, 'original / FAST (reference)', s=S_TR, beta=B_TR, gamma=G_TR)
tc_o = top_clearance(W0d, 'original / slow')
tc_5 = top_clearance(edit_approach(W0d, 0.5), 'approach +0.5 / slow')
tc_7 = top_clearance(edit_approach(W0d, 0.7), 'approach +0.7 / slow')
tc_9 = top_clearance(edit_approach(W0d, 0.9), 'approach +0.9 / slow')
tc_72 = top_clearance(edit_release_progress(edit_approach(W0d, 0.7), 2.0), 'app +0.7 & prog k2.0 / slow')
tc_7f = top_clearance(edit_approach(W0d, 0.7), 'approach +0.7 / FAST', s=S_TR, beta=B_TR, gamma=G_TR)
```