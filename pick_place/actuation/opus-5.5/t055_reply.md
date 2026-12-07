HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. The policy's joint_vel readings (its arm feedback and "still travelling → keep the gripper open" cue) are therefore miscalibrated, so it closes the gripper early on the slow, delayed approach and pushes or topples the carton.

The train-only kinematic maps reproduce the aggregate probe results on eps 0–19 (orig: 7 vs 9 narrow arrivals; vel ×1.9: 1 vs 4; median opening identical). Per-episode agreement is only moderate (r = 0.58–0.72), as expected for a chaotic closed loop. So I will rely on aggregate counts, not single episodes. Now I will run the target-plant arrival probe from the 80 unseen initial states (train eps 20–99) for orig, vel ×1.4, ×1.7 and ×1.9. With 80 states, narrow-arrival rates have a standard error of about 5 percentage points. A drop from roughly 40% to under 20% at ×1.7–1.9 would confirm the recalibration generalises beyond the recorded episodes. Similar rates would show the earlier benefit was specific to those 20 states.

```python
import time
t_ = time.time()
eps80 = range(20, 100)
R100 = {}
for nm_, Wd_ in [('orig', W), ('vel1.4', make_edit({'joint_vel': 1.4})), ('vel1.7', make_edit({'joint_vel': 1.7})), ('vel1.9', make_edit({'joint_vel': 1.9}))]:
    r_, s_ = summ100(Wd_, 'tg', eps80, KMT)
    R100[nm_] = r_
    print('%-7s TARGET plant, 80 new states:' % nm_, s_)
print('time %.0fs' % (time.time() - t_))
```