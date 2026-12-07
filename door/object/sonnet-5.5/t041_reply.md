HYPOTHESIS: In the target environment the handle (and latch) resists turning much more than in training (about 10x less handle motion per unit arm motion). The policy also reads small contact-geometry and gripper shifts and pushes about 3x too weakly there, so the handle stalls at 0.75-1.07 rad before the latch releases.

Run 21 found that scaling the output columns of a few turn/pull-selective hidden units by about 3 improves the target turn actions (L1 1.90 to about 1.1) with only a small change to the reach actions on training data (dTR reach about 0.1). I have not yet checked the other two things I need before choosing a final edit. First, whether the edit stays at or below the training policy's own push level, since a1 already saturates at about 1.0 in training. Second, whether it leaves non-contact phases untouched. I'll first list the kernel's variables so I can reuse earlier objects. Then I'll recompute the per-phase action statistics for the target and training data, to separate "policy too weak" from "policy pushes in the wrong direction".

```python
import numpy as np, pandas as pd
print([k for k in globals().keys() if not k.startswith('_')][:120])
tg = np.load('/data/target_rollouts.npz'); tr = np.load('/data/train_rollouts.npz')
print({k: tg[k].shape for k in tg.files})
print(open('/work/notes.md').read()[-300:])
</br>
```