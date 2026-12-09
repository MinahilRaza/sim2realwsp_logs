HYPOTHESIS: The robot's control loop sends the arm command only every 5th policy step (10 Hz) as a 0.2 s trajectory through a blocking SDK call, so the arm responds much later and more slowly than the 0.04 s delay of the training rollouts, and the policy then oscillates around goals it reaches.

The training action term matches the robot wrapper in structure: same action filter, same hold gate with the same default parameters (enter below 0.02 m for 0.4 s, exit above 0.04 m), and a delay line placed between the filter and the reference generator. The simulated reference is applied to the PD joints every step with no send rate or trajectory duration, which the robot path adds. One detail to keep in mind is that the training reference generator is a per-step discrete acceleration-limited form, while the robot uses a 10-substep analytic version; I have not compared their outputs. I will read the remaining part of the terms file (observation terms and forward kinematics) to confirm the observation is built the same way on both sides.

```python
print(s[38000:])
```