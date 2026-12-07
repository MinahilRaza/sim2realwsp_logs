HYPOTHESIS: Robot0's joint controller has about half its damping in the target environment; the policy keeps the two arms in step by issuing commands at or beyond the clip limit and relying on the damping-limited speed, so a faster robot0 gets ahead of robot1, strikes its handle while its descent command is still saturated, lifts its side faster and oscillates in the hold.

Ranking units by the phase-balanced score roughly halves the collateral effect in the reach: the largest mean shift of a raw command falls from 0.10 to 0.04 on robot0's arm, from 0.17 to 0.08 on robot1's arm and from 0.10 to 0.02 on the grippers, and the rms change of executed actions in the reach falls from 0.090 to 0.049 on training states and from 0.092 to 0.062 on target states. The price is a larger effect in the hold (executed rms 0.056 to 0.071 on training states, mean shift up to 0.03), because the balanced score picked a few units that are cheap early but busier late. Both phases matter, the reach because target failures start there and the hold because it lasts 350 steps close to the torque limit, so I would like a choice that is not bad in either. A natural criterion for that is the worst phase: rank each unit by its largest per-phase attribution and take the lowest. I will compare that third ranking with the two I have on the same per-phase table, and then fix the unit set. If the worst-phase ranking gives a reach effect near the balanced choice and a hold effect near the original choice, I will use it; otherwise I will take the balanced one, since the early phases decide whether the grasp happens at all.

```python
mx0 = att0_ph.max(0); mx1 = att1_ph.max(0)
U0m = np.argsort(mx0)[:7]; U1m_all = np.argsort(mx1)[:9]
print('worst-phase ranking: layer-0 units', U0m, ' layer-1 units', U1m_all)
print('  layer-0 per-phase attribution:'); print(np.round(att0_ph[:, U0m], 3))
print('  layer-1 per-phase attribution:'); print(np.round(att1_ph[:, U1m_all], 3))
for nm, a, b in [('all-states choice', U0b, U1all), ('phase-balanced', U0c, U1c_all), ('worst-phase', U0m, U1m_all)]:
    print('%-18s predicted rms effect per output by phase (reach, appr/lift, middle, hold): %s' % (nm, np.round(np.sqrt(((att0_ph[:, a] ** 2).sum(1) + (att1_ph[:, b] ** 2).sum(1)) / 16), 3)))
phase_table(build_freed_only2(U0m, U1m_all), 'worst-phase units, freed only:')

# overall numbers for the three choices on all recorded states
for nm, a, b in [('all-states choice', U0b, U1all), ('phase-balanced', U0c, U1c_all), ('worst-phase', U0m, U1m_all)]:
    Wd = build_freed_only2(a, b)
    r = raw_out(Wd, O_tr)[0]; rt = raw_out(Wd, O_tg)[0]
    print('%-18s executed rms change overall: train %.4f target %.4f | gripper sign flips train %.4f / %.4f | steps 0-80 only: train %.4f target %.4f' % (
        nm, np.sqrt(((np.clip(r, -1, 1) - act_tr) ** 2).mean()), np.sqrt(((np.clip(rt, -1, 1) - act_tg) ** 2).mean()),
        (np.sign(r[:, 7]) != np.sign(raw_tr[:, 7])).mean(), (np.sign(r[:, 15]) != np.sign(raw_tr[:, 15])).mean(),
        np.sqrt(((np.clip(r, -1, 1) - act_tr)[T_tr < 80] ** 2).mean()), np.sqrt(((np.clip(rt, -1, 1) - act_tg)[T_tg < 80] ** 2).mean())))
```