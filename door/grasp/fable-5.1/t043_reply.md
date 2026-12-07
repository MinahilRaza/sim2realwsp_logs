HYPOTHESIS: unknown — but the target door seems harder to keep open (maximum hinge angles are lower, 0.36–0.39 vs 0.40, and in ep 1 the door opens to 0.30 then swings back to 0.27), and reaching/turning sometimes fails (ep 5 never reaches, ep 14 turns only 0.91 rad), suggesting changed door/handle dynamics (e.g. stiffer latch/handle spring or heavier door).

The phase table shows the target failures are heterogeneous: ep 5 never gets near the handle (handle max 0.20), ep 14 turns the handle only 0.91 rad and never opens, ep 1 opens the door to 0.30 but it drifts back to 0.27; ep 7 reaches 60 steps late. Surprisingly, two training failures (ep 9, 11) succeed in the target. I now need to look at the detailed time courses in the target failures: hinge angle and handle angle vs time, grip distance, and gripper opening, compared to the matched training episode. In particular I want to know whether the door drifts closed after the pull (a restoring force/damping change) and whether the handle slips out of the gripper (friction change).

```python
np.set_printoptions(precision=3, suppress=True, linewidth=200)
def show(i, ts):
    print(f"--- ep {i} ---  t   | train hz hq d g  | target hz hq d g")
    for t in ts:
        a=O_tr[i,t]; b=O_tg[i,t]
        print(f"{t:3d} | {a[6]:.3f} {a[13]:.3f} {np.linalg.norm(a[10:13]):.3f} {a[60]:.3f} | {b[6]:.3f} {b[13]:.3f} {np.linalg.norm(b[10:13]):.3f} {b[60]:.3f}")
show(1, list(range(0,500,25)))
show(5, list(range(0,200,10)))
show(14, list(range(0,500,25)))
```