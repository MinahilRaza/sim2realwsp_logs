HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz, which causes the sustained oscillation.

This part of the training code confirms a 0.5 action filter, a delay line on the filtered target, the acceleration-limited reference, and an optional hold gate in training too. Next I will read the delay line, hold parameters, the reference advance and update rate, and the observation terms for velocities and history. That is needed to reproduce the training loop exactly in a surrogate and to check there is no observation difference I have missed.

```python
a = src.find('class _DelayLine'); print(src[a:a+2500])
a = src.find('def _hold_params'); print(src[a:a+1500])
a = src.find('def _hold_init'); print(src[a:a+3500])
a = src.find('class ContinuousArmJointTargetAction'); print(src[a:a+3000])
a = src.find('class ArmEncoderKinematicsObs'); print(src[a:a+4500])
```