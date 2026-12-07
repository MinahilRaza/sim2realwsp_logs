HYPOTHESIS: The weaker target gripper fingers explain the jams: finger 1 is pinned by the lever during approach (ep5, ep7, ep16, ep9) while the policy keeps pushing because it reads aperture from finger 2. ep14 looks like a second failure mode in which the gripper ends up beside or above the lever rather than around it.

The ep14 trace shows a different picture from ep5. By t120 both fingers are fully open (+40.5/-40.0 mm) and the handle is turned to 0.91 rad. The hinge stays at 0.02 and d sits at 4.4 cm, against 1.4-2 cm in training holds. The policy turned the latch without grasping the lever and then kept commanding "open" (a7 about -0.4). After t120, A1 is exactly neutral in this state (q1 = -q2), so it can only help ep14 during the early asymmetric window (t60-90, q1 = 31-34 mm). Before analysing that, I need the definitions of my earlier helpers (local frame, push measure, effort, phase metrics) so the comparisons stay consistent with past numbers. I will print their sources.

```python
import inspect
for fn in ['to_local','cmd_local','cmd_local_batch','effort','jam_report','side_report','phase_labels','phase_metrics','obs_alpha','trace_push','task_dir','approach_stats','turn_stats']:
    try:
        src = inspect.getsource(globals()[fn])
        print(f'===== {fn} =====\n{src[:1500]}')
    except Exception as ex:
        print(f'===== {fn}: source unavailable ({ex})')
```