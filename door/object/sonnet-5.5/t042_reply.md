HYPOTHESIS: In the target environment the handle (and latch) resists turning much more than in training, about 10x less handle motion per unit arm motion. The policy also pushes about 3x too weakly there because it reads small contact-geometry and gripper shifts, so the handle stalls at 0.75-1.07 rad before the latch releases.

The last run failed with a syntax error: I left a stray `</br>` tag at the end of the code block, so nothing ran and nothing was learned. I'll rerun the same inspection without it: list the kernel variables from earlier runs, load both rollout files, and print the end of the notes file. Then I'll compare per-phase action statistics between target and training to see whether the policy is too weak or pushing the wrong way. If the target actions point the same way as training but are weaker, a gain edit on the turn/pull pathway is justified. If the direction differs, a different fix is needed.

```python
import numpy as np, pandas as pd
print([k for k in globals().keys() if not k.startswith('_')][:120])
tg = np.load('/data/target_rollouts.npz'); tr = np.load('/data/train_rollouts.npz')
print({k: tg[k].shape for k in tg.files})
print(open('/work/notes.md').read()[-300:])
```