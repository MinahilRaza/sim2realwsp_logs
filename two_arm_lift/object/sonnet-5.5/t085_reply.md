HYPOTHESIS: The target pot is scaled 1.2x, so its handles sit 2.8 cm higher. The policy's feedforward approach, which has almost no height feedback, lands the grippers on top of the bar or rim, where they stay stuck. It also holds the pot only about 12 cm up, close to the 10 cm threshold.

I now have an evaluation chain for the approach phase. `model_rollout` runs a closed-loop policy rollout through the fitted joint-dynamics model and FK, with the pot fixed. `handle_frame_path` then expresses the gripper path in the handle frame. Finally `cross_stats` gives the radial offset when the gripper first drops below 3 cm above the bar, mapped to the empirically binned stuck probability. So far A, B and C have only been checked for hold height and training neutrality. I will now compare original, A, B and C on all 20 target initial states for predicted stuck probability and crossing geometry, and time the runs. Confirmation that a candidate addresses the approach failure would be a lower Pst and a less negative rad@x (crossing nearer the bar) in the target, without creating hovering.

```python
import time
orig = {k: load_original(k) for k in NAMES}
print('Wc==orig', all(np.allclose(Wc[k], orig[k]) for k in NAMES))
t0=time.time()
for nm, Wn in [('orig', orig), ('A', WA), ('B', WB), ('C', WC)]:
    P,_ = eval_weights_model(Wn, tg, range(20), T=61)
    print(f'{nm:5s} TG', cross_stats(P), f'({time.time()-t0:.0f}s)')
```