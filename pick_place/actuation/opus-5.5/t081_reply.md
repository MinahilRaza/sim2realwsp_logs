HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed, and the policy, which reads its low joint_vel as "arriving", closes the gripper too early and above or off the carton, toppling it or pinching weakly.

Run 80 showed best_1 (joint_vel ×1.4 + qpos predictor) speeds the final descent in the target-plant probe from −0.083 to −0.116 cm/step. On the train plant the rate stays about the same (−0.24 vs −0.215). So the edit makes the policy wait for a lower hand before closing, and does not change arm dynamics in training much. The remaining concern from my notes is that best_1 is soft-plant specific: 40/100 train-plant probe episodes never close. I need to know whether the predictor or the vel scaling causes this, and whether a milder variant keeps most of the target gain while staying robust if stiffness or delay differ somewhat. First I'll check which helper functions (make_edit, probes) survived in the kernel, so I can reuse them instead of rebuilding.

```python
import os, numpy as np
names = [k for k,v in globals().items() if callable(v) and not k.startswith('_')]
print(sorted(names)[:200])
print(edited())
print(open('/work/notes.md').read()[:1500])
```