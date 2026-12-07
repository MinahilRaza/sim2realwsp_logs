HYPOTHESIS: The target robot0 joint impedance controller has about half the damping (zeta ≈ 0.53 instead of ≈ 1.05). Robot0's saturated reach commands drive it about 1.8x faster, it overshoots and pushes the pot, its grasp fails, and robot1 then misses its handle too.

The kernel survived the restart. The FK model, the closed‑loop reach simulator (sim_batch_f), the metrics, and build_G1 / mean_replace / intended are all still defined. To compare alternatives without rebuilding anything, I need to know exactly what these functions compute: signatures, which dynamics parameters they use, and what metric they return. I will print their source. This settles whether the saved edit is exactly build_G1's output, and which reach‑model call I can reuse to score other fixes in both environments.

```python
import inspect
for fn in ['build_G1', 'mean_replace', 'candG', 'candG1sub', 'sim_batch_f', 'metrics2', 'intended', 'phi', 'lim', 'cand_act']:
    try:
        src = inspect.getsource(globals()[fn]); print('=====', fn); print(src[:1800])
    except Exception as ex:
        print(fn, 'ERR', ex)
```