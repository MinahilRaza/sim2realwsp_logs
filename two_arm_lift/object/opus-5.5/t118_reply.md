HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks. The hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

The failure-by-failure check shows the gate acts on a large share of the observed stalls, but not all:

| Seed | Arm(s) acted on (share of stalled steps) | Verdict |
|---|---|---|
| 0 | robot1 (100%); robot0 stalls just outside the 13 cm radius | partly addressed |
| 4 | robot0 (70%) | addressed |
| 5 | robot0 (62%) | addressed |
| 7 | robot1 (100%), robot0 (26%) | addressed / partial |
| 8 | robot0 (47%) | partly addressed |
| 9 | robot1 (100%), robot0 (10%) | robot0 wanders far sideways |
| 1, 3, 10 | — | not addressed (failures far sideways, below the band, or at a radius overlapping real side-bar grasps) |
| 11 | — | hold failure; only E1's higher hold helps |

I won't widen the radius, because that range overlaps legitimate side-bar grasps in both environments. I'll record this analysis and the final state in the notes and then finish with WG5 as the submitted edit.

```python
with open('/work/notes.md', 'a') as f_:
    f_.write("""
## FINAL (runs 116-118)
- Submitted check (run 116): target stall states gate-on 59%/67%; where on, cmd r0 [23,0,-22] -> [17,4,+7] mm, r1 [8,-30,-12] -> [2,-28,+21]; up>0 99-100%.
  Hold up-cmd submitted = E1 (target 26.1/16.0 vs orig 22.5/8.4). Gate-on train t<80 7%/6%, t>=100 2%; target t<80 44%/35%.
- Per-failure coverage (recorded target failures): addressed seeds 4,5 (r0), 7 (r1 + r0 partial), 8 (r0 partial), 0/9 (r1 only);
  not addressed: 1 (r0 far sideways side +7), 3 (r0 below band, r1 rh 13.2-14), 10 (r1 rh~13.2-14); 11 = hold failure (E1 helps).
- Expected target success: orig ~27% -> ~40-55% (uncertain; contact behaviour after unloading not modelled).
- FINAL SUBMISSION = WG5 (/work/edited == /work/best_3).
""")
print(open('/work/notes.md').read()[-1500:])
```