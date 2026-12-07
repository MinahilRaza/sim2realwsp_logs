HYPOTHESIS: the target door's contact dynamics (likely higher hinge/handle resistance or lower handle friction) make the hand slip relative to the lever; the policy responds by opening the gripper fully (a7 goes negative during the pull), after which the lever slips out and the door stops or drifts back.

Slip in the target correlates strongly with the hand's sideways offset from the handle (r=-0.74) and with finger opening, and the fingers end fully open in 17/18 target successes versus partially closed in training. Before deciding on a fix I need the other two failure modes: ep 5 (never reaches: d stays 0.035, handle max 0.2) and ep 14 (handle stalls at 0.91 rad with the hand 3.3 cm below the lever). I'll print their key observations and actions around the critical phase (steps 30–140) to see whether these are also slip/lost-hook failures (hand pushing past the lever) or a different approach-phase failure.

```python
for i,ts in [(5,range(28,130,6)),(14,range(40,240,10))]:
    print(f"=== target ep {i}:  t | hz hq | dx dy dz | g a7 | eef z | mean|a0:7|")
    for t in ts:
        o=O_tg[i,t]; a=A_tg[i,t]
        print(f"{t:3d} | {o[6]:.3f} {o[13]:.3f} | {o[10]:+.3f} {o[11]:+.3f} {o[12]:+.3f} | {o[60]:.4f} {a[7]:+.2f} | {o[51]:.3f} | {np.abs(a[:7]).mean():.2f}")
```