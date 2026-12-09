HYPOTHESIS: unknown (candidates: a longer or irregular arm command delay or lag on the real robot, or the extra hold gate and sending logic in the controller)

The wrapper's observation building, forward kinematics, action mapping and reference generator use the stated constants. It also has a hold gate, enabled by default, that can freeze the arm action, and a `predict` function that looks meant to compensate for SDK trajectory lag. Next I will read the control loop to see when and how the arm commands are sent, with what trajectory duration and lookahead, and how the state is read. A command path that adds lag compared with the training environment's 0.04 s delay would support the lag hypothesis.

```python
src = open('/data/robot_code/run_controller_python_spot_arm.py').read()
print(src[:19000])
```