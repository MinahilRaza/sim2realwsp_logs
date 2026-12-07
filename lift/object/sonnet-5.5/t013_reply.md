HYPOTHESIS: the larger target cube keeps the closed-finger width at 0.050 m aligned and up to about 0.070 m for a corner (diagonal) grasp. The policy reads the finger-width inputs as a measure of grasp progress, so it behaves as if the gripper had not finished closing: the lift is slower and delayed, and the grasp is less secure.

In the failed and marginal target episodes the width settles at 0.060-0.070 m. A cube rotated near 45° gives a diagonal grasp of about 1.41 times the face width, which is 0.059 m in training and about 0.069 m for the larger cube. The lift is also visibly slower in the target (the hand rises from 0.836 to 0.854 in about 36 steps in ep 10, against about 20 steps in training). I'll check how much the policy depends on the finger inputs (W0 columns 56-59) and how sensitive its action is to the finger reading in two states: the open state (approach) and the held state. This tells me whether a physically motivated rescaling of the width reading (divide by the cube scale of about 1.17) is safe in both.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
mu = np.asarray(NORM['obs_mean'] if isinstance(NORM, dict) else NORM[0]); 
print(type(NORM), (list(NORM.keys()) if isinstance(NORM, dict) else None))
```