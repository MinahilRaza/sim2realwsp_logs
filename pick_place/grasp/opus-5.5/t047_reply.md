HYPOTHESIS: The target gripper's command ramp is about 3x slower. In the original policy the slowly closing fingers read as stalled, so it lifts too early and misses the grasp. When a grasp does happen, the longer closing lets the hand descend further and grip low on the carton. Low grips then lift slowly and release late, and the 20-step opening delay pushes the drop further along the carry path.

Run 45 confirms low grips are harmful even in training. Grips with offset ≤ 3 cm above the carton centre succeed in only 4 of 8 training episodes and have a longer release lag (median 8 steps). Grips at 4.5-5.5 cm succeed in 96% (49 of 51) with a lag of 1. Seed 4's target failure (offset 0.024) fits this; seed 17 has a normal offset but a lift that started 22 steps late.

This raises a risk for Fix A. It makes the slow closure read as training-speed closure. The policy's "descend while fingers are closing" response would then continue for the full roughly 20-step closure, which could make grips lower.

I need to quantify that. I will estimate eef dz per step from arm actions, using a forward-kinematics Jacobian if the kernel still holds my FK model from earlier runs. I will compare original and Fix A over all target closing steps. First, I check what the kernel still has.

```python
print([k for k in globals().keys() if not k.startswith('_') and k not in ('In','Out','exit','quit','get_ipython')])
```