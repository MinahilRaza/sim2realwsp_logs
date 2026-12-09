HYPOTHESIS: The robot command path (10 Hz SDK trajectory commands of 0.2 s duration to an extrapolated reference, plus real-arm latency) produces a much larger and different effective lag than training's 0.04 s delay with 500 Hz PD tracking. The policy, which expects a fast-responding arm, then over-commands and oscillates or overshoots near the goal.

The training config confirms the arm action is a delayed (0–0.2 s in PPO, 0.04 s fixed in these rollouts) accel-limited reference updated at 500 Hz. The PD gains are Kp 200/150, and the Kd is noted as "six-axis Kd=4". PPO fine-tuning included arm delays up to 0.2 s, so the policy has some delay robustness in principle. Next I will look at the training action term (ArmJointTargetActionCfg: delay buffer, filter, reference, gravity compensation), the hold-gate equivalent, and the observation term. I will grep for those sections of action_and_observation_terms.py. If training had no hold gate, or the robot's hold gate behaves differently, that is a second candidate cause.

```python
import re
lines = tsrc.split('\n')
print(len(lines))
for i,l in enumerate(lines):
    if re.match(r'^(class|def) ', l) or 'hold' in l.lower() and ('def ' in l or 'class ' in l):
        print(i, l)
```