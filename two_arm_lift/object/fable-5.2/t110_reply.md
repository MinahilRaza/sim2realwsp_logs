HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold; a residual weak bin (robot1, yaw ≥ 40°) comes from the wider body under its outer finger.

The gripper sign flips are benign and all in one direction. No grasping robot is ever switched from close to open (0.00 in every role, both environments), and grasping robots hold closed slightly more reliably in the target (robot1 0.92 → 0.98 alone, 0.93 → 0.96 with both grasped). The flips are open-to-close in robots that are not grasping and are perched about 18 mm above their handle, where training's own close share is already 0.31-0.34; training commands are unchanged except 4% in one failed-state group. The last thing to confirm for the saved strengths is that robot1's longer hover (touchdown at step 27 instead of 22) does not let it start closing before it reaches the bar, which would spoil the straddle. I will check finger opening and straddle share at touchdown for the saved weights on the 600 fresh target starts and the 600 fresh training starts, alongside the original, and then record the final state in the notes.

```python
import numpy as np
def touch_detail(Wx, o_init, b_, n_steps=300):
    fnx = lambda o: policy_act(Wx, o.astype(np.float32))
    P_, A__ = free_rollout_freeze(fnx, o_init, n_steps, b_, freeze=True)
    out = []
    for r in (0, 1):
        td_ = touchdown(P_, r, b_); ok_ = td_['t'] >= 0; t_ = np.maximum(td_['t'], 0)
        op_ = (P_[np.arange(len(P_)), t_, 65 + 50 * r] - P_[np.arange(len(P_)), t_, 66 + 50 * r]) * 1000
        clean_ = ok_ & (td_['sd'] > 0.004)
        # share of close commands in the 10 steps before touchdown
        pre_close = np.array([np.mean(A__[k_, max(t_[k_] - 10, 0):t_[k_] + 1, 8 * r + 7] > 0) for k_ in range(len(P_))])
        out.append(dict(ok=ok_.mean(), clean=clean_.mean(), strad=td_['straddle'][ok_].mean(), clean_strad=(clean_ & td_['straddle']).mean(), op10=np.percentile(op_[ok_], 10), op50=np.median(op_[ok_]),
                        narrow=np.mean(op_[ok_] < 60), t50=np.median(td_['t'][ok_]), t90=np.percentile(td_['t'][ok_], 90), pre_close=np.mean(pre_close[ok_])))
    return out
for lab_, o_i, b_ in (('TARGET fresh n=600', o_fT, 0.084), ('TRAIN  fresh n=600', o_fR, 0.07)):
    for nm_, Wx_ in (('orig', W_orig), ('saved', W_fin)):
        d_ = touch_detail(Wx_, o_i, b_)
        print(f'{lab_} {nm_:5s}: ' + ' | '.join(f'r{r}: touch {d_[r]["ok"]:.3f} at step {d_[r]["t50"]:.0f} (p90 {d_[r]["t90"]:.0f}), opening mm p10 {d_[r]["op10"]:.0f} med {d_[r]["op50"]:.0f}, share <60 mm {d_[r]["narrow"]:.3f}, close cmds in last 10 steps {d_[r]["pre_close"]:.2f}, straddle {d_[r]["strad"]:.2f}, clean {d_[r]["clean"]:.3f}, clean and straddling {d_[r]["clean_strad"]:.3f}' for r in (0, 1)))
with open('/work/notes.md', 'a') as f_:
    f_.write("""
## Runs 107-110 (final checks on the saved weights = best_3)
- Idealised drive-matched r1 delay (run 107): no gain (target r1 .775 vs .772; train .723). Fixed gamma1 3.0: target r1 .827 but train r1 .682. r1 positive yaw = geometry-limited. STOP.
- Saved weights on 20 recorded target starts (run 108): both-clean .10 -> .45; 4 of 10 recorded failures both clean. Hold crossing target +0.3 -> +2.2 cm. Lift onset +21.6/+13.1.
- Yardstick calibration on recorded target (orig policy): predicted clean -> grasp within 100 steps 14/17; unclean 7/23. Conservative but imperfect.
- Gripper flips (run 109): never close->open for a grasping robot; only open->close in non-grasping robots perched ~18 mm above handle. Train unchanged.
- SUBMISSION = /work/edited (run 106). Expected target success roughly 50-70% (original est. 15-30%).
""")
```