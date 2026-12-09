HYPOTHESIS: In the target environment the arm really oscillates around the goal after reaching it. The cause is the different command path: 10 Hz SDK trajectory commands to a 0.2 s-ahead predicted reference, plus a jittery control loop (step period 7–75 ms instead of a fixed 20 ms). This adds lag the policy's near-goal feedback was not tuned for.

The finite-difference fingertip speed confirms real motion in the target. It correlates 0.76–0.92 with the observed tip_vel and averages 0.28–0.40 m/s after first `near`. In training the finite-difference speed (~0.2 m/s) is only joint-position noise (corr ≈ 0), and the observed speed is 0.04 m/s. A second finding: the target loop period is irregular (mean 21.8 ms, std 10 ms, min 7 ms, max 75 ms), while training is exactly 20 ms. Next I will open one robot log and look at the step-period pattern (is it periodic with the 5-step send?). I will also measure the lag between the reference (`arm_ref_q`), the sent command (`sent_arm`) and the measured joints (`arm_q`). This quantifies the effective delay and the oscillation frequency. A lag much larger than training's ~0.04–0.06 s, with an oscillation period of a few hundred ms, would confirm a delay-induced limit cycle.

```python
import glob
pfiles = sorted(glob.glob('/data/robot_logs/policy_debug_*.csv'))
lfiles = sorted(glob.glob('/data/robot_logs/locomotion_debug_*.csv'))
df = pd.read_csv(pfiles[1])
print(df.shape)
cols = [c for c in df.columns if not c.startswith('onnx.session.in.obs')]
print(cols)
print(df[['step','t','loop_t','sent_arm_t','sent_arm_duration','hold_held','dist_tip_goal']].head(30).to_string())
```