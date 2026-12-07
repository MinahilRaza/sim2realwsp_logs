HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff, so the arm moves slower. The policy reads low joint velocity and acceleration as "arrived" and starts closing the gripper early while the hand is still misaligned, which topples the carton or produces bad grasps.

The last run compared the original policy with candidate "A" in my data-fitted loop probe. A widened the opening at arrival in several target-plant episodes (e.g. eps 7, 13, 14). Seven episodes still close early ([9, 10, 11, 12, 15, 16, 19]), and A also narrows some train-plant episodes. The notes do not record exactly what A was, so I can't build on it or justify it yet. I will first inspect the persistent kernel to recover A's definition and the probe functions. This run is bookkeeping only and tests nothing about the hypothesis. If A is recoverable as a joint_vel/joint_acc input-column rescale, the next step is to quantify it and compare it with an output-gain alternative.

```python
import types, numpy as np
g = {k: v for k, v in globals().items() if not k.startswith('_')}
skip = {'In','Out','exit','quit','get_ipython'}
rows = []
for k, v in g.items():
    if k in skip or isinstance(v, types.ModuleType):
        continue
    if isinstance(v, np.ndarray):
        rows.append((k, 'ndarray', str(v.shape)))
    elif isinstance(v, dict):
        rows.append((k, 'dict', str(list(v.keys())[:8])))
    elif callable(v):
        rows.append((k, 'callable', ''))
    else:
        rows.append((k, type(v).__name__, str(v)[:60]))
for r in sorted(rows, key=lambda r: (r[1], r[0])):
    print(r)
print(open('/work/notes.md').read()[:3000])
```