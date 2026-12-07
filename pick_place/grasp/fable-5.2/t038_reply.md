HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); extra gripper read-out weight on a close vote of approach-progress units and on carry-progress units 2 and 76 restores the training timing of grip and release, provided the close vote does not close the fingers before the hand is around the carton.

Episode 66 is not a premature release in the carry: the edited read-out stays strongly positive through the hold (+5 to +7) and flips at about step 115–118, 7–10 steps before the original open command, which is the intended lead. The "−60" came from the replay registering the grip at step 71, eleven steps before the training grip, because the simulated fingers had already narrowed to the carton width during this far-carton approach, after which the pre-grasp open commands were misread as a release. So the real question from this episode is on the grasp side: for far cartons the close vote switches on early in the long, low hover, and the fingers may reach the carton width several steps before the hand has finished positioning. The onset table also shows the carry-progress units switch on a median of 24 steps before the training release (5–95%: 15–38) at carton y ≈ −0.10 and 7 cm of lift, which is why the moderate β works as a graded lead. I will now quantify early closing properly: for all training trajectories (grouped by carton position) and the target approaches, the hand height above the carton when the simulated fingers reach the carton width, the margin while the hand is still high, and how many steps before the training grip this happens, for α = 0.5, 0.75 and 1.0.

```python
def approach_replay_stats(Wd, O, eps_info, gm):
    """eps_info: list of (episode index, grasp width m, reference grip step, group label). Free-finger replay up to ref grip + 6."""
    rows = []
    for (e, wg, t_ref, g) in eps_info:
        T = min(t_ref + 8, 499)
        w, a7 = finger_replay(Wd, O, e, T, gm)
        relz = O[e, :T + 1, 2]
        reach = np.where(w[20:T + 1] <= wg + 0.001)[0] + 20
        t_reach = reach[0] if len(reach) else T + 1
        high = np.where(relz[20:T + 1] > 0.075)[0] + 20
        rows.append(dict(ep=e, grp=g, wg=wg * 1000, reach_vs_ref=t_reach - t_ref, relz_reach=relz[min(t_reach, T)] * 100,
                         margin_high=(w[high].min() - wg) * 1000 if len(high) else np.nan,
                         relz_final=relz[t_ref] * 100))
    return pd.DataFrame(rows)

info_tr = [(e, r0['wg'], r0['t_ct'], xg_ep[e]) for e, r0 in REF.items()]
print('TRAINING trajectories with TARGET gripper: when/where do the simulated fingers reach the carton width? (reach_vs_ref = steps relative to the training grip step)')
for nm, Wd in [('orig', W), ('a=0.5', vote_edit2(alpha=0.5, beta=1.75)), ('a=0.75', vote_edit2(alpha=0.75, beta=1.75)), ('a=1.0', vote_edit2(alpha=1.0, beta=1.75))]:
    d = approach_replay_stats(Wd, O_tr, info_tr, GM_T)
    for g in ['near', 'mid', 'far']:
        s = d[d.grp == g]
        print(f' {nm:7s} {g:4s} n={len(s):2d}: reach vs training grip: median {s.reach_vs_ref.median():+.0f} [10-90: {s.reach_vs_ref.quantile(.1):+.0f},{s.reach_vs_ref.quantile(.9):+.0f}], min {s.reach_vs_ref.min():+.0f}'
              f' | hand height above carton centre at reach (cm): median {s.relz_reach.median():.1f}, max {s.relz_reach.max():.1f} (final grasp height median {s.relz_final.median():.1f})'
              f' | margin to carton width while hand high: min {s.margin_high.min():.1f} mm, n<3mm: {int((s.margin_high < 3).sum())}')

e = 66; r0 = REF[e]
w66, a66 = finger_replay(vote_edit2(alpha=0.75, beta=1.75), O_tr, e, r0['t_ct'] + 6, GM_T)
print(f'\nep 66 approach (far carton, grasp width {r0["wg"]*1000:.1f} mm, training grip at {r0["t_ct"]}, lift onset {tl_tr[e]}):')
print('    t | a7 orig | a7 edit | close vote | sim opening | train opening | relz cm | rel y cm')
for t in range(40, r0['t_ct'] + 6, 3):
    print(f' {t:4d} | {Z_tr[e,t,7]:+5.2f} | {a66[t]:+5.2f} | {vC_tr[e,t]:+.2f} | {w66[t]*1000:5.1f} | {finger_width(O_tr[e,t])*1000:5.1f} | {O_tr[e,t,2]*100:5.1f} | {O_tr[e,t,1]*100:+5.1f}')
```