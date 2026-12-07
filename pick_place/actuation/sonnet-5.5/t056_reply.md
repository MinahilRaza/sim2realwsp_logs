HYPOTHESIS: The target environment has a 2-step action delay (arm and gripper) and a softer arm controller (kp about 19-20 instead of 50), which make the arm slower and the policy's velocity-based gripper gate too weak, so it closes early; the delayed loop also drives a slow limit cycle.

Run 52 shows the input-scaling factor is not a tuned point. As c rises from 1.0 to 2.0, the premature-close fraction at 0.17-0.25 m falls smoothly from 0.28 to 0.08 in the target data, and c = 1.4 gives 0.10, near the training value of 0.06. Early far-away closes drop from every target episode to 10% at c = 1.4 and to none at 1.6-2.0. a7 while grasped stays flat at about 0.95 and rises slightly while lifting. Training behaviour changes little (grasp a7>0 0.905 to 0.904). Before finishing I'll append this to the notes and run a final sanity check that the saved tensors keep the original names, shapes and dtypes and contain only finite values.

```python
import numpy as np
with open('/work/notes.md', 'a') as f:
    f.write("""
## UPDATE (run 52): sweep of input-scale c (anchor raw zero), open-loop on recorded obs
 c=1.0: target premature-close (.10-.13/.13-.17/.17-.25) .29/.20/.28, early-close eps 1.00, lift a7>0 .874
 c=1.2: .23/.16/.15, 0.45, .906 | c=1.4: .20/.15/.10, 0.10, .919 | c=1.6: .19/.15/.09, 0.00, .925 | c=2.0: .18/.16/.08, 0.00, .940
 train (same metric) orig .18/.11/.06; c=1.4 .09/.09/.02; grasp a7>0 .905 -> .904. Smooth plateau -> c=1.4 is not a tuned point.
## FINAL: /work/edited == /work/best_2 = Edit A (c=1.4 on vel/acc inputs about raw zero, arm output rows x0.5). Re-saved in run 51.
""")

ok = True
for n in NAMES:
    o = load_original(n); e = load(n)
    same_shape = o.shape == e.shape; same_dtype = o.dtype == e.dtype; finite = bool(np.isfinite(e).all())
    changed = not np.array_equal(o, e)
    print(f"{n:3s} shape {e.shape} dtype {e.dtype} same_shape={same_shape} same_dtype={same_dtype} finite={finite} changed={changed}")
    ok &= same_shape and same_dtype and finite
print("edited():", edited(), " all ok:", ok)
# final forward-pass sanity on target obs: actions finite and in range
a = np.asarray(policy_act(current_weights(), tg['obs'].reshape(-1, 64)))
print("actions finite:", bool(np.isfinite(a).all()), " range:", float(a.min()), float(a.max()))
```