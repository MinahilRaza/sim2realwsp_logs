HYPOTHESIS: In the target, contact between the fingers and the cube behaves slightly differently (less forgiving of marginal grasps), so grasps that are clean in training sometimes fail in the target; I still have to identify which signal first carries the difference.

Run 81 showed that clean grasps hold identically in the two environments. For the 14 episodes that lift in both, the cube-to-eef offset differs by only 0.35 cm on average, finger opening by 0.3 mm, and drift is small. The target differences are confined to a few marginal episodes: ep 0 and 8 drift down by 3-5 cm, ep 6, 15 and 16 never lift, and ep 18 lifts late. So "friction is generally too low" is not supported. The change shows up only in how the contact event itself plays out. Next I align all matched episodes at close onset and look at which observation group and which action dimension diverge first, and by how much, from 5 steps before close to 40 steps after. If gripper_qvel and finger position diverge before joint_acc, the change is in finger/cube contact (stiffness, friction or mass). If joint_acc diverges first, it is arm-side. This tells me which input pathway the policy misreads.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
F = OBS_FIELDS
sd = np.sqrt(NORM['obs_var'] + NORM['epsilon']) if isinstance(NORM, dict) else None
print(type(NORM), (list(NORM.keys()) if isinstance(NORM, dict) else None))
```