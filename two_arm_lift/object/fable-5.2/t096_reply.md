HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold; a residual weak bin (robot1, yaw ≥ 40°) comes from the wider body under its outer finger.

For robot1 the sequencing is preserved: its first close command comes at +8 mm above the handle in training (original) and at +9 mm in the target under `best_2`, against +1 mm for the original in the target. For robot0 the metric is uninformative, because in the target its "first close command" is at step 0 for every weight set including the original, 40 mm above the handle, whereas in training it is at step 26. That may be a one-step blip at the start, or it may mean robot0 partly closes its fingers early in the target, which would matter for whether it can straddle the bar. I will look at the gripper command sign and the finger opening over the first 60 steps, for robot0 and robot1, in the recorded data of both environments and in the unfrozen `best_2` predictor rollout. If robot0's fingers are fully open at touchdown in the target under `best_2`, the blip is harmless; if they are partly closed, I have found a further target-specific effect that needs its own explanation.

```python
import numpy as np
ts_ = [0, 1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 35, 40, 50, 60]
def grip_timeline(lab, A_, O_):
    for r in (0, 1):
        cmd_ = A_[:, :, 8 * r + 7]; op_ = (O_[:, :, 65 + 50 * r] - O_[:, :, 66 + 50 * r]) * 1000
        print(f'{lab:26s} r{r} close-cmd share: ' + ' '.join(f't{t}:{(cmd_[:, t] > 0).mean():.2f}' for t in ts_))
        print(f'{"":26s} r{r} opening mm med:  ' + ' '.join(f't{t}:{np.median(op_[:, t]):.0f}' for t in ts_))
grip_timeline('TRAIN recorded (orig)', trD['actions'], trD['obs'])
grip_timeline('TARGET recorded (orig)', tgD['actions'], tgD['obs'])
for nm_ in ['orig  TRAIN', 'orig  TARGET', 'best_2 TARGET', 'best_2 TRAIN']:
    P_, A__ = DT[nm_]
    grip_timeline('PRED ' + nm_, A__, P_)
# opening at touchdown in the frozen predictor (the yardstick) for best_2 target vs orig train
for nm_, env_, b_ in [('orig', 'TRAIN', 0.07), ('best_2 (3.03/1.41)', 'TARGET', 0.084), ('orig', 'TARGET', 0.084)]:
    R_ = CMP[nm_][env_]; P_ = R_['P']
    for r in (0, 1):
        t_ = np.maximum(R_['td'][r]['t'], 0)
        op_ = (P_[np.arange(len(P_)), t_, 65 + 50 * r] - P_[np.arange(len(P_)), t_, 66 + 50 * r]) * 1000
        print(f'{nm_:20s} {env_:6s} r{r} finger opening at touchdown mm: p10 {np.percentile(op_, 10):.0f} med {np.median(op_):.0f} p90 {np.percentile(op_, 90):.0f} | straddle share {R_["td"][r]["straddle"].mean():.2f}')
```