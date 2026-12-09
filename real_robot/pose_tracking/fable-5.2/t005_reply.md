HYPOTHESIS: The robot's control loop sends the arm command only every 5th policy step (10 Hz) as a 0.2 s trajectory through a blocking SDK call, so the arm responds much later and more slowly than the 0.04 s delay of the training rollouts, and the policy then oscillates around goals it reaches.

The training config shows the reference generator runs at 500 Hz and feeds simulated PD joints directly, with the arm delay drawn from 0 to 0.20 s in PPO training and fixed at 0.04 s for the recorded training rollouts. The robot path instead adds a 10 Hz send rate and a 0.2 s trajectory on top of the same reference generator, which the training side has no counterpart for. The policy was therefore trained with delays up to 0.20 s, so whether the robot's effective delay exceeds that range is the open question. I will now read the training action and observation terms (first part) to check how the delay, hold gate and observation history are implemented there, and whether anything else differs from the robot wrapper.

```python
s = open('/data/train_env_code/action_and_observation_terms.py').read()
print(len(s))
print(s[:38000])
```