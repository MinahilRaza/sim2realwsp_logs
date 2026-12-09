HYPOTHESIS: unknown (candidate: the real arm executes the reference as an SDK trajectory with extra latency/slowness compared with the 0.04 s delay and 0.10 s tracking of training)

The first half of the controller shows `ARM_CMD_DURATION = 0.2` and `PUBLISH_FREQ = 10` — arm commands may be sent as 0.2 s single-point trajectories at only 10 Hz instead of a 50 Hz reference, which would make the real arm lag the reference generator substantially. I now read the rest of the controller (the control loop: how often `_send_arm_trajectory` is called, whether it uses `predict()` for lag compensation, and the loop timing), and then the step-test data. Confirmation would be: arm commands sent every ~0.1 s with a 0.2 s duration and a measured arm response that lags the reference by hundreds of ms.

```python
print(src[18000:36000])
```