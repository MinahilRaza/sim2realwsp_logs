HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 93 clarified the base-clearance geometry. Only the palm comes near the assumed base cylinder; both fingers keep at least 24 mm even with the shift. During the pull and hold the hand does not rotate with the lever (its approach axis stays mostly downward), so a corner of the wide palm box tilts toward the latch axis. With V4's shift that corner is at -4.7 mm (5th percentile) to -0.2 mm (median) in the pull. My palm model is a sharp-cornered box, whereas the real hand has rounded ends, so this is grazing contact at worst, and contact with a part on the handle axis cannot turn the handle or move the door.

The design choice is therefore between two margins: clearance of the finger around the lever tip at the crossing (tight: 1-6 mm, same as training) and room at the base in the pull. A slightly smaller shift would relax both, at the cost of hook depth, which V10 gives back in the turn. Which side deserves more margin depends on how critical the crossing is.

The training failures can tell me that. This run examines the 6 failed training episodes against the 94 successes: finger position and clearance at the crossing, hook overlap, and how far the handle and door got. If the failures are crossings where the finger landed on the lever instead of passing around it, the crossing is the critical margin and a smaller shift is justified; if they fail for unrelated reasons, I keep the nominal 45 mm.

```python
print(inspect.getsource(crossing_stats)[:1800])
cs = crossing_stats(TR, 100, 0.025)
print(cs.columns.tolist())
fails = np.where(TR['success'] < 0.5)[0]
print('failed training episodes:', fails)
cs2 = cs.copy()
cs2['max_q'] = [TR['obs'][i][:, 13].max() for i in range(100)]
cs2['max_h'] = [TR['obs'][i][:, 6].max() for i in range(100)]
cs2['final_h'] = [TR['obs'][i][-1, 6] for i in range(100)]
cs2['ret'] = TR['episode_return']
hk = np.array([hook_x(TR, i) for i in range(100)])
cs2['hook_x'] = hk[:, 0]; cs2['overlap'] = 25.0 - hk[:, 0] + 10.5
if 'f1x' in cs2 and 'f1_halfwidth_x' in cs2:
    cs2['cross_clear'] = cs2.f1x - 25.0 - cs2.f1_halfwidth_x
print(cs2.loc[fails].round(2).to_string())
print('successes summary:'); print(cs2.loc[succ_tr].describe().loc[['min', '25%', '50%', '75%', 'max']].round(2).to_string())
```