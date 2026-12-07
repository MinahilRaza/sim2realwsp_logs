HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's descent is feed-forward (ignores height inputs) so the fingertips land on top of the handle loop/wall while still 4–9 cm inboard of the bar, friction stalls the arm, and the gripper never reaches the bar.

The kernel state survived: all helpers and arrays from runs 41–80 are still defined, and /work/edited is bit-identical to /work/best_2 (candidate 2 'float'). Before new analyses I need to see the rest of the namespace (names after 'd_app') so I can reuse the FK / zdot / rel-vector / gate helpers rather than rebuild them. I will list them and print the source signatures of the key functions (build_float, the gate predicate, rel computation), then move on to the training-recovery check described above.

```python
import inspect
print(g[200:])
for fn in ['build_float','build','build_dir','crossing_stats']:
    if fn in globals() and callable(globals()[fn]):
        try:
            src = inspect.getsource(globals()[fn]); print('----', fn, len(src)); print(src[:1800])
        except Exception as e: print(fn, 'no source', e)
```