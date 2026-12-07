HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed, and the policy, which reads its low joint_vel as "arriving", closes the gripper too early and above or off the carton, toppling it or pinching weakly.

The helpers are intact. closure_summary(Wd, JM, d, fdkey) runs the calibrated first-closure probe over 100 initial states, given a joint step-map JM, a delay d and a finger-dynamics key. I need the plant configurations I used before (target d2, d1, d3, mid-stiff, train), so I'll list the dict and array globals that hold them. Then, in the next run, I'll put vel-only variants (×1.2, ×1.3, ×1.4) next to best_1 on all plants. That tells me which component causes the train-plant non-closure.

```python
for k, v in list(globals().items()):
    if k.startswith('_'): continue
    if isinstance(v, dict) and len(v) < 50 and k not in ('OBS_FIELDS','NORM','SHAPES'):
        print(k, type(v).__name__, list(v.keys())[:12])
    elif isinstance(v, np.ndarray) and v.ndim == 3 and v.shape[0] == 7:
        print(k, 'ndarray', v.shape)
print([k for k in globals() if k.startswith('JM') or k.startswith('PL') or k.startswith('FD')])
```