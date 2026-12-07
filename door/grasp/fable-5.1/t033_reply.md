HYPOTHESIS: the target gripper is too weak to shove the lever/door geometry or to hold the pull load; the policy deadlocks when finger 1 jams during opening and loses pinch efficiency during the pull, with no single input driving the stalled command (the stall is mechanical)

The attribution shows no single observation field recreates the training advance command—the deadlock arises from the physically blocked configuration itself—so an input-side edit cannot cleanly resolve the wedge. Before choosing a fix, I will examine the third target failure (ep 1: door reached 0.303 at t≈242 then fell back to 0.271) to see whether the policy stops pulling after the hook slip, continues pulling but loses ground, or pushes the door back with the hooked finger; this determines whether a stronger/longer pull (an output-scaling edit on the pull joints) would convert such borderline episodes into successes.

```python
e=1; o=tg['obs'][e]; a=tg['actions'][e]; o1=tr['obs'][e]; a1=tr['actions'][e]
print('TARGET ep1: t | hinge | handle | q0 q1 | eef x y z | hx hy hz | a[0:7] | a7')
for t in range(150,500,20):
    print(f'{t:3d} | {o[t,6]:.3f} | {o[t,13]:.3f} | {o[t,60]:.4f} {o[t,61]:+.4f} | {np.round(o[t,49:52],3)} | {np.round(o[t,10:13],3)} | {np.round(a[t,:7],2)} | {a[t,7]:+.2f}')
print('TRAIN ep1:')
for t in range(150,500,35):
    print(f'{t:3d} | {o1[t,6]:.3f} | {o1[t,13]:.3f} | {o1[t,60]:.4f} {o1[t,61]:+.4f} | {np.round(o1[t,49:52],3)} | {np.round(o1[t,10:13],3)} | {np.round(a1[t,:7],2)} | {a1[t,7]:+.2f}')
```