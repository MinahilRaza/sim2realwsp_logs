HYPOTHESIS: In the target the policy usually gets the box to the goal but cannot hold it there for 1 s, possibly due to latency or a changed velocity/command path near the goal, so episodes drag on with many laps.

The labels show 15/16 target successes, but times are long (20-419 s) and laps are large (median about 2.3 vs 0.72 in training). Several target runs reach at_goal much earlier than success: r181051_02 at step 4127 vs 14101, r181051_05 at 4626 vs 20176, r184104_01 at 3872 vs 10848. So a big part of the problem is the final settle-and-hold phase, though approach and push may also be slow. I'll read one terminal log to see status lines, warnings and operator inputs. I'll also look at the columns of a push_debug and control_debug CSV, to see whether the controller's velocity limit, smoothing, timing or arm locking differ from training. Warnings about latency, velocity clamping or deadband would point to the command path. If the logs look clean, the difference is more likely in the robot's physical response.

```python
import glob
logs = sorted(glob.glob('/data/robot_logs/terminal_*'))
txt = open(logs[5]).read()
print(len(txt.splitlines()))
print('\n'.join(txt.splitlines()[:60]))
print('...')
print('\n'.join(txt.splitlines()[-40:]))
```