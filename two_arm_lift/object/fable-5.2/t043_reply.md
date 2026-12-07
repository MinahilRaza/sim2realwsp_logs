HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's timed, saturated shoulder descent then lands the open gripper on the rim or bar top before it is horizontally aligned and stalls there, and its absolute hold height leaves a thinner lift margin.

Run 42 recovered what the two components are. Component A subtracts a phase direction of h1 from the shoulder rows (rows 1 and 9 of W2, plus b2). Component B is a size-proportional vertical re-reading in W0 columns 2, 9, 12 and b0, with a size signal s = (mean handle z - pot z - 0.06)/0.014 that is 0 for the training pot and 1 for the target pot. My concern with A is the narrow strength window seen in run 40 (x0.85 and x1.15 both much worse), because the phase direction only drops from 1.0 to 0.58 when the gripper is aligned. A direction that reads horizontal alignment itself, built from the misaligned-hovering versus aligned-twin class means, should have full contrast, tolerate a wider strength range and also lift a stalled gripper off the rim. Before building it I need the exact signatures of `aligned_twin`, `free_rollout`, `touchdown` and the candidate-evaluation helpers, so this run prints their source. The alignment hypothesis will be confirmed later if such a direction separates misaligned from aligned states with little overlap and stays near zero in the grasp, lift and hold phases.

```python
for n in ['aligned_twin','free_rollout','touchdown','target_init_from_train','h1_of','collect','summarize','score','make_dir','contrast','hold_stats','hold_sens','build_obs','rebuild_robot_fields','move_robot','pot_variant']:
    if n in globals() and callable(globals()[n]):
        try:
            s = inspect.getsource(globals()[n])
        except Exception as ex:
            s = f'<no source: {ex}>'
        print(f'===== {n} =====\n{s[:1500]}\n')
```