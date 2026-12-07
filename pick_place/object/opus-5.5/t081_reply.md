HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.85 cm lower), so the policy closes its gripper at the absolute height that suited the 16 cm carton. That height is at or above the short carton's top, so the fingers close on air or tip the carton.

Run 80 compared ways of making the policy perceive its hand as higher than it is. The exact per-frame remap gave a surrogate first-close "good" rate of 0.95 in target and 0.98 in train. The constant "mean-direction" version, which can be written as a bias edit, gave 0.94 and 0.96. The base policy gives 0.34 in target. My notes do not record the code and parameters of runs 69-80. Before building on these results, I will check which variables and functions still exist in the kernel and recover the recent cell sources if the kernel keeps a history. If the kernel still holds the F2 builder, I can reproduce the mean-direction edit and check it, then save it. Otherwise I will rebuild it from the notes.

```python
import types, sys
g = {k: v for k, v in globals().items() if not k.startswith('_')}
skip = {'In','Out','exit','quit','get_ipython'}
summary = []
for k, v in g.items():
    if k in skip or isinstance(v, types.ModuleType): continue
    if isinstance(v, np.ndarray):
        summary.append(f"{k}: ndarray{v.shape}")
    elif callable(v):
        summary.append(f"{k}: func")
    elif isinstance(v, (int, float, str, bool)):
        summary.append(f"{k}: {type(v).__name__}={str(v)[:40]}")
    elif isinstance(v, (dict, list, tuple)):
        summary.append(f"{k}: {type(v).__name__} len {len(v)}")
    else:
        summary.append(f"{k}: {type(v).__name__}")
print(len(summary)); print(' | '.join(summary)[:6000])
hist = globals().get('_ih', None) or globals().get('In', None)
print('history available:', hist is not None, (len(hist) if hist is not None else None))
if hist is not None:
    print([ (i, len(c)) for i, c in enumerate(hist)][-15:])
```