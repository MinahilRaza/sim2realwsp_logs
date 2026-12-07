HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

The kernel still holds the run 69-80 tools: build_edit, transform_const, transform_exact, Delta = 0.037, the edit dict WE, the joint shift dqE, plus the surrogate rollout and stats functions. There is no cell history, so I will try inspect.getsource to recover the code that defines the F2 edit. That tells me exactly what the "mean-direction" variant does. If the source is unavailable, I will reconstruct the edit from the WE tensors by diffing them against the original weights.

```python
import inspect
for fn in ['build_edit','transform_const','transform_exact','shift_hand','synth_obs','rollout']:
    try:
        src = inspect.getsource(globals()[fn]); print(f"==== {fn} ({len(src)} chars)"); print(src[:2200])
    except Exception as ex:
        print(fn, 'NO SOURCE', type(ex).__name__, ex)
print('Delta', Delta, 'dqE', np.round(dqE,4))
Wo = W_orig
for k in NAMES:
    dW = WE[k]-Wo[k]; print(k, 'changed entries', int((np.abs(dW)>1e-9).sum()), 'max', float(np.abs(dW).max()))
```