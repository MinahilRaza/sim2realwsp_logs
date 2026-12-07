HYPOTHESIS: unknown

The step-0 observations already differ between the matched episodes, by up to 0.016, even though the episodes are meant to start from the same initial state. So some observation field is shifted or scaled in the target. Separately, the failing episodes get the cube lifted (reward 1) and then lose it, so there is also a holding or dynamics problem. I'll look at which fields differ at step 0 and how, then at the lift-and-drop timing.

```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
diff0 = O_tg[:,0]-O_tr[:20,0]
for name, sl in OBS_FIELDS.items():
    dd = diff0[:, sl]
    print(f"{name:20s} mean diff {dd.mean(0).round(4)}  std {dd.std(0).round(4)}")
```