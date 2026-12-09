HYPOTHESIS: unknown (candidate: the real arm executes the reference as an SDK trajectory with extra latency/slowness compared with the 0.04 s delay and 0.10 s tracking of training)

The wrapper reproduces the training command path (filter, reference generator, hold gate), and it has a `predict(seconds)` method "to compensate the SDK trajectory execution lag", which hints that the real arm lags the reference. Next I read the controller (how `sent_arm` and `sent_arm_duration` are formed, loop timing) and the step-test data to quantify the real arm's response. If the step test shows the joint reaches the target much later than the ~0.1 s time constant of training (e.g. several hundred ms of latency), the cause is likely a larger effective delay/lag in the target environment.

```python
src = open('/data/robot_code/run_controller_python_spot_arm.py').read()
print(len(src))
print(src[:18000])
```