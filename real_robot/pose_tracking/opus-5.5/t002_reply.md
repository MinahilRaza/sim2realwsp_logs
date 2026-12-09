HYPOTHESIS: unknown

COLUMNS.md shows that the robot logs record every stage of the command path: action → hold gate → filter → clip → reference generator → sent command (sent_arm_t / sent_arm_duration) → measured arm_q. The training file has the matching stages. The likely places for a sim-to-real gap are timing (the loop rate and how often commands are actually sent), the trajectory duration of sent commands, the hold gate, and real arm latency. I will now read the step-test README, config.py, console.py and the robot control loop to see how commands reach the arm. I am looking for anything the training environment does not model, such as commands sent only every few steps, extra latency, or a trajectory duration that adds lag.

```python
print(open('/data/robot_checks/README.md').read())
print(open('/data/robot_code/config.py').read())
print(open('/data/robot_code/console.py').read())
import json
print(open('/data/edit_rules.json').read()[:3000])
src = open('/data/robot_code/run_controller_python_spot_arm.py').read()
print(src[:30000])
```