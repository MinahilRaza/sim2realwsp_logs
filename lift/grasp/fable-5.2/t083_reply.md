HYPOTHESIS: The target cube is about 3x heavier, so the arm sags under load in holds, and the cube is not pushed to the finger centre during grasping, leaving an off-centre clamp whose sideways-error reading (g2c_y, finger asymmetry) and tilt reading drive the hand down or freeze it.

The discrepancy is explained. In the first approach (t < 70) the edit changes arm actions by 0.0004 in training and 0.0005 in target, with a maximum of 0.004. The large "open hand" change in training comes entirely from 568 steps where the cube is tipped over by more than 45 degrees, which is where the tilt edit is meant to act. Clean episodes are nearly unchanged in grasping (0.024-0.026), and holds get the intended lift bias (a1 -0.07, a3 +0.01, a5 +0.01 to +0.02).

One thing I have only checked for closed-hand frozen states is what the edited policy does with an open hand over a tipped cube. I will look at those 568 steps: which episodes they are, whether the original policy was idle there, and whether the edited policy's commanded hand motion points towards the cube, using next-step hand displacement from the kinematics fit if it is still in the kernel. If the commanded motion points at the cube and the gripper stays open until close, the tilt edit turns these dead ends into re-grasp attempts; if it points away or closes in mid-air, I would need to weaken that edit.

```python
import numpy as np
g = globals()
cands = [k for k, v in g.items() if not k.startswith('_') and (callable(v) or isinstance(v, np.ndarray)) and k not in ('np',)]
print('kernel names:', sorted(cands)[:120])
```