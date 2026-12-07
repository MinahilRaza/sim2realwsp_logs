HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. Arm actions are already saturated during the approach, so the hand descends ~3× slower near the carton. The policy's closing pulses, fired at the train-learned height and corrected only after the fingers visibly move, now overshoot by ~2 delayed steps (minima 44–46 mm vs ~58 mm in train). The fingers end up narrower than the 50 mm carton while still above it.

The last run explains why the output-gain candidate B could not help. Joints 1, 3, 5 and 6 are saturated (|a| > 0.98) 80–100% of the time in the 30 steps before closing onset, in both environments. So no gain change can bring back train-speed descent; the slower arm has to be absorbed by when and how hard the gripper closes. The a7 traces also show a delay signature. In train, the opening stops falling one step after the policy reverses to -1 (58→59→69). In target, it keeps falling for two more steps (60→46→44), giving the deeper notches. To compare fixes on the gripper decision (vel/acc cue rescaling, the gripper_qvel/qpos pathway, closing-drive strength), I need my closed-loop probe. I will print the source of run_probe, probe_full and arrival_summary to recall their interface and what they model. This is bookkeeping; it does not test the hypothesis.

```python
for fn in [run_probe, probe_full, arrival_summary, arrival_probe]:
    src = inspect.getsource(fn)
    print('=====', fn.__name__, len(src))
    print(src[:2300])
```