HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

The globals CQ, CV and CA have been refitted since the cell-38 rollout was written. CQ[:,0] is now about 0.034 per action unit, where the notes give about 1.0, and CA is a (7,2) array. So the validated surrogate used in run 80 must be a later-defined function with its own model. The variable listing was cut at 6000 characters, so I will list every user function with the cell it was defined in (from __code__.co_filename) and print the source of those from cells after 60. That should turn up the run 80 rollout and evaluator, which I need to reproduce the reported numbers before testing new variants.

```python
fns = []
for k, v in list(globals().items()):
    if isinstance(v, types.FunctionType):
        fnm = v.__code__.co_filename
        if fnm.startswith('<cell-'):
            fns.append((int(fnm[6:-1]), k))
fns.sort(); print(fns)
for c, k in fns:
    if c >= 60:
        try:
            src = inspect.getsource(globals()[k]); print(f"==== {k} (cell {c})"); print(src[:1400])
        except Exception as ex: print(k, 'NO SOURCE', ex)
```