HYPOTHESIS: The weak target fingers stall under the policy's lateral or approach push. The policy reads aperture from finger 2, so it keeps pressing when finger 1, on the handle side, is pinned by the lever. A1 (read finger 1) makes it back off in exactly those states.

ep9 shows a variant of the jam. Finger 1 is pinned fully closed (0.0 mm) for 240 steps, finger 2 only reaches -22..-30 mm, and the push is mainly along local x (-37 mm toward the handle) with a near-zero lateral component. The original policy reads "half open" from finger 2 and stays balanced. Under A1 it reads the closed finger 1 and gives a clear retreat (lateral -40, z +25), the same direction as the recorded escapes. This kind of retreat is what lets finger 1 reopen (2.2 mm/step at lateral push ≤ 0 in the target data). To test generality beyond the target, I will check why training ep9 and ep11 failed even with strong fingers. If they are also finger-1-lag jams and A1 produces a retreat there too, the edit addresses a general mechanism (the policy ignoring the handle-side finger) rather than a target-specific patch. That would also predict a small gain in the training environment.

```python
for e in [9, 11]:
    q_ = Otr[e,:,60:62]; d_ = np.linalg.norm(Otr[e,:,h2e],axis=1)
    print(f'TRAIN ep{e}: handle max {Otr[e,:,13].max():.2f}, hinge max {Otr[e,:,6].max():.3f}, min d {100*d_.min():.1f} cm')
    ts=list(range(30,500,40)); trace_push(Otr, Atr, e, ts)
    cA=cmd_local_batch(Otr[e,ts], act(Otr[e,ts],W_A1))
    print('  A1 push:', ' '.join(f't{t}[{c[0]:+.0f},{c[1]:+.0f},{c[2]:+.0f}]' for t,c in zip(ts,cA)))
```