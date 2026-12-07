HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop/wall earlier and further inboard than in training, and there the arm sticks instead of sliding outward and down onto the bar as it does in training.

The handle frame's first axis is "inward" (handle → pot centre), so positive 'out' values are indeed inboard of the bar. The old `intended_motion` is stale (`jac` later gained a `yaw` argument); I will look at `jac`'s signature and the newer `intended_batch` helper, then rerun the stall-detail comparison with the working version.

```python
print(inspect.getsource(jac)[:600]); print('----'); print(inspect.getsource(intended_batch)[:1200])
print('yaw0' in globals() and yaw0, 'BASE' in globals() and BASE)
```