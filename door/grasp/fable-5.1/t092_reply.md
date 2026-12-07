HYPOTHESIS: the target gripper is slower (finger speed capped at 0.05 m/s); the policy regulates finger opening like a servo (a7 increases by +0.42 when fingers are set more open) with a phase-dependent setpoint (close while far, open at 4–7 cm, re-close on the lever below 4 cm), and the slower fingers lag this schedule so the lever is met with a half-closed finger that jams.

The schedule is clear: a7 > 0 for d > 8 cm, strongly negative (open) for 4–7 cm, then positive again below 4 cm (grasping the lever: fingers blocked at ≈0.035/−0.03). The counterfactual shows the policy's a7 reacts strongly to the finger positions (+0.42 when fingers are set fully open), i.e. it servoes the finger opening, and the arm actions also depend noticeably on finger state (|da| up to 0.35), so arriving with a different finger state does alter the arm's path. Before deciding between "open earlier" and other fixes, I need to see the exact finger/command time course around the opening window in a failing pair (ep5) and a successful pair (ep0): finger positions, qvel, a7 and d step by step from t=28 to 60. This shows whether the target fingers lag by a few steps (then shifting the opening window outward in d is the right fix) or get blocked by the lever (then arriving with wider fingers is needed).

```python
for e in [5, 14]:
    for lab, o, a in [('tr', otr, atr), ('tg', otg, atg)]:
        print(f'--- ep{e} {lab}: t: d | grip0 grip1 | qvel0 | a7')
        row = []
        for t in range(28, 64, 2):
            d = np.linalg.norm(fld(o[e], 'handle_to_eef_pos')[t]); g = fld(o[e], 'gripper_qpos')[t]; v = fld(o[e], 'gripper_qvel')[t, 0]
            row.append(f'{t}:{d:.3f}|{g[0]:.3f},{g[1]:.3f}|{v:+.3f}|{a[e][t,7]:+.2f}')
        print('  '.join(row[:9])); print('  '.join(row[9:]))
```