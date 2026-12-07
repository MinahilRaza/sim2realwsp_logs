HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed, and the policy, which reads its low joint_vel as "arriving", closes the gripper too early and above or off the carton, toppling it or pinching weakly.

The sensitivity check shows best_1 sits on a broad plateau, not a sharp peak:
- vel 1.3–1.5 gives 30–46 good closures on target d2, versus 3 for orig.
- Predictor tau 0.05–0.15 s gives 38–43 good closures.
- Adding the physically consistent joint_acc rescale (×1.3 or ×1.7) changes results by only ±4, within probe noise.

So the fix does not depend on finely tuned constants, and I keep the minimal version (no acc term) because acc scaling hurt in the earlier arrival probe. The probe still predicts ~50% "high" closures on the target. Recorded target success given a good closure is only 0.67, so later-phase failures also matter: the grasp lost before lift (ep 9), the drop during lift (ep 18), and the release outside the compartment at x = 0.158 (ep 13). Next I'll check whether release placement is systematically shifted in the target recordings, i.e. a second plant-caused failure mode, or only one outlier. A consistent shift of release x across target episodes would point to a carry-phase cause worth fixing; an isolated case would not justify an edit.

```python
print(inspect.getsource(release_info)[:900])
obs_tg_ = obs_tg if 'obs_tg' in globals() else None
ri_tg = [release_info(obs_tg, e) for e in range(20)] if obs_tg_ is not None else None
ri_tr = [release_info(obs_tr, e) for e in range(100)]
print('target', ri_tg[:20])
print('train sample', ri_tr[:10])
```