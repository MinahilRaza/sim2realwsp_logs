HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers are still 15-25 mm too wide when the arm starts its timed lift (no grasp, carton tipped) and the release finishes ~13 steps late (carton carried past the compartment edge).

Gating the release advance on the carry-progress units removes the spurious open commands after reversal (1%, same as the original, against 8% through the phase units) and advances the open command by a median 9 steps at kappa 2.0 and 11.5-12 at kappa 2.5. The plain bias shift is clearly worse on release: it adds 13 close commands inside the release window on training states, so it would delay or undo the release. The per-episode advance is spread out (training 6-16 steps at kappa 2.5; target seeds 4 and 17 jump to 24-25), so before choosing kappa I need the slack on the early side. Specifically: how many steps before the training release point is the held carton already over its compartment with a margin, and at what height. If the carton is safely over the compartment at least 5-8 steps before the usual release, a kappa of 2.0-2.5 cannot cause a drop outside; if not, kappa must be smaller. I will also print where the carton is in the recorded target carries at the steps where the edited release would occur.

```python
print(Rt.columns.tolist(), len(Rt), len(Rg))
XLO_, XHI_, YLO_, YHI_ = -0.095, 0.10, 0.035, 0.28
def slack_table(dd, Rsub, key, lag, label, margin=0.02):
    rows = []
    for _, r in Rsub.iterrows():
        e = int(np.where(dd['seed'] == r.seed)[0][0]); to = int(r.t_open); o = dd['obs'][e]
        mp = o[:, 7:10]
        inside = (mp[:, 0] > XLO_+margin) & (mp[:, 0] < XHI_-margin) & (mp[:, 1] > YLO_+margin) & (mp[:, 1] < YHI_-margin)
        trel = to + lag
        # first step (after lift) from which the carton stays inside (with margin) until the release
        t_in = trel
        while t_in > 0 and inside[t_in-1]: t_in -= 1
        rows.append(dict(seed=int(r.seed), t_open=to, slack=trel - t_in, in_at_rel=bool(inside[min(trel,499)]), x_rel=mp[min(trel,499), 0], y_rel=mp[min(trel,499), 1], z_rel=mp[min(trel,499), 2],
                         z_m5=mp[trel-5, 2], z_m10=mp[trel-10, 2], x_m5=mp[trel-5, 0], y_m5=mp[trel-5, 1], x_m10=mp[trel-10, 0], y_m10=mp[trel-10, 1],
                         spd=np.linalg.norm(mp[trel, :2]-mp[trel-5, :2])/5*1000))
    df = pd.DataFrame(rows)
    print(label, 'n=%d' % len(df))
    print('  slack (steps before release point at which carton is already inside with %.0f mm margin): p10 %.0f p25 %.0f median %.0f p75 %.0f p90 %.0f ; share slack>=5: %.2f, >=8: %.2f, >=12: %.2f'
          % (margin*1000, *np.quantile(df.slack, [.1, .25, .5, .75, .9]), (df.slack >= 5).mean(), (df.slack >= 8).mean(), (df.slack >= 12).mean()))
    print('  carton at release: x med %.3f (p10 %.3f, p90 %.3f), y med %.3f (p10 %.3f p90 %.3f), z med %.3f | 5 steps earlier: x %.3f y %.3f z %.3f | 10 steps earlier: x %.3f y %.3f z %.3f | carton speed before release %.1f mm/step'
          % (df.x_rel.median(), df.x_rel.quantile(.1), df.x_rel.quantile(.9), df.y_rel.median(), df.y_rel.quantile(.1), df.y_rel.quantile(.9), df.z_rel.median(),
             df.x_m5.median(), df.y_m5.median(), df.z_m5.median(), df.x_m10.median(), df.y_m10.median(), df.z_m10.median(), df.spd.median()))
    return df
st_tr = slack_table(D['tr'], Rt, True, 7, 'TRAIN (release = open cmd + 7)')
st_tg = slack_table(D['tg'], Rg, False, 20, 'TARGET recorded (release = open cmd + 20)')
print(st_tg.round(3).to_string())
```