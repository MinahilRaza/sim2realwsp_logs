HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); extra gripper read-out weight on a close vote of approach-progress units and on carry-progress units 2 and 76 restores the training timing of grip and release in the target environment.

The early-closing check is reassuring. On training trajectories with the target gripper, the close vote at α = 0.75 moves the step at which the fingers reach the carton width from +6, +6, +9 steps after the training grip (near, middle, far) to +3, +2, +1, and when they get there the hand is essentially at grasp height (median 4.5–5.2 cm above the carton centre versus 4.3–5.0 final; maximum 6.1 cm for middle and far cartons). The opening stays at least 8.5 mm (middle) and 11.8 mm (far) above the carton width while the hand is still high; the single near-carton outlier exists with the original weights too. Episode 66 is the earliest case (12 steps early, hand 6.1 cm above the carton centre, about 2 cm below its top). At α = 1.0 far cartons are slightly early (median −1) and middle ones on time. To choose between 0.75, 0.85 and 1.0 I will look per episode at the real target approaches: the step at which the fingers reach the carton width relative to lift onset, and the hand height there, aiming for as many episodes as possible within the training range without contact while the hand is high.

```python
rowsA = {}
for al in [0.75, 0.85, 1.0]:
    rowsA[al] = target_grasp_eval(vote_edit2(alpha=al, beta=1.75))
o = target_grasp_eval(W)
t0 = pd.DataFrame({'seed': o.seed, 'x': o.x.round(3), 'wg': o.wg.round(1), 'lift_tg': o.tl, 'lift_tr': [tl_tr[idx_tr[j]] for j in range(20) if tl_tg[j] > 0],
                   'reach_orig': o.reach_rel_lift})
for al in [0.75, 0.85, 1.0]:
    t0[f'reach_a{al}'] = rowsA[al].reach_rel_lift.values
    t0[f'relz_a{al}'] = rowsA[al].relz_at_reach.round(1).values
    t0[f'minhigh_a{al}'] = (rowsA[al].min_high - rowsA[al].wg).round(1).values
print(t0.to_string())
for al in [0.75, 0.85, 1.0]:
    d = rowsA[al].dropna(subset=['wg'])
    print(f'alpha={al}: within [-6,+4] of lift onset: {int(((d.reach_rel_lift >= -6) & (d.reach_rel_lift <= 4)).sum())}/{len(d)}; later than +4: {int((d.reach_rel_lift > 4).sum())}; earlier than -6: {int((d.reach_rel_lift < -6).sum())};'
          f' max hand height at reach {d.relz_at_reach.max():.1f} cm; min margin while hand high {(d.min_high - d.wg).min():.1f} mm')
d = o.dropna(subset=['wg'])
print(f'orig      : within [-6,+4]: {int(((d.reach_rel_lift >= -6) & (d.reach_rel_lift <= 4)).sum())}/{len(d)}; later than +4: {int((d.reach_rel_lift > 4).sum())}')
```