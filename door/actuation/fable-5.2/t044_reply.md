HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the handle turn is force-limited and slows to well under 60% speed, while joint 1 keeps advancing at close to its free speed, so on rotated doors joint 1 reaches about 0.8 rad (where the policy stops pushing) before the handle reaches the 1.2 rad that releases the latch.

The table makes the release criterion concrete. The latch lets go at about handle 1.2 rad (hinge jumps from 0.045 to 0.07-0.08). Every target success crosses 1.2 rad with q1 at or below 0.81, and every target-specific failure only reaches 1.0 rad at q1 0.70-0.81. In training the hardest doors also cross late (q1 0.78-0.79), so the policy's posture-based schedule was already marginal there. In the failing episodes joints 2 and 3 are saturated throughout the last stretch, so the saved edit can only help there through joints 0 and 1, plus an earlier head start.

Joint 1 moves at 0.10 rad/s in the target against a free speed of about 0.127, so it is only lightly loaded. I therefore need to know which joints actually produce handle torque and whether speeding joint 1 up helps or hurts. I will first check whether the forward-kinematics and Jacobian helpers from earlier runs are still in the kernel, then compute the handle-tangent direction in joint space at the stretch states. If the minimum-norm joint motion along the handle arc has large components on joints 0, 4, 5 or 6 that the policy leaves unsaturated, there is spare force to recruit. If it is dominated by the already saturated joints 2 and 3, the force budget is exhausted and only sequencing can help.

```python
import types
g = globals()
cands = [k for k, v in g.items() if isinstance(v, types.FunctionType) and not k.startswith('_')]
print("functions in kernel:", cands)
arrs = [(k, getattr(v, 'shape', None)) for k, v in g.items() if isinstance(v, np.ndarray) and not k.startswith('_')]
print("arrays in kernel:", arrs[:80])
others = [k for k, v in g.items() if not k.startswith('_') and not isinstance(v, (types.FunctionType, np.ndarray, types.ModuleType))]
print("other names:", others[:120])
```