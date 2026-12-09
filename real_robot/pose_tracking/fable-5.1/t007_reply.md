HYPOTHESIS: the real arm's response to the command path differs from training (the step test shows the SDK trajectory follows a commanded point within ~0.2 s with ~0.05 s latency, which is actually faster than the training reference+PD model), so the mismatch is probably in the relation between the policy's reference and the actual joint motion in the recorded rollouts, which I now need to measure directly

The step test refutes "the real arm is simply much slower": a 0.08 rad step with a 0.2 s trajectory reaches 50% at 0.13 s and 90% at 0.20 s, while the training path (0.04 s delay + tau 0.10 s reference) reaches 90% only at ~0.31 s. But the step test used small steps; large motions and the 10 Hz command staleness could behave differently. I will now load the robot logs and compare, step by step, the measured arm joints `arm_q` against the wrapper's reference `arm_ref_q` and the sent command, and in training `arm_q` against `reference_q`, to measure the actual lag/tracking error in both environments, and check the hold gate and the fingertip distance traces. Confirmation: a systematic difference in joint tracking (lag, lead, gain, or saturation) between the two environments during the recorded rollouts.

```python
import glob, os
files = sorted(glob.glob('/data/robot_logs/policy_debug_*.csv'))
logs = []
for f in files:
    df = pd.read_csv(f, low_memory=False)
    logs.append(df)
print(len(logs), logs[0].shape)
cols = list(logs[0].columns)
print([c for c in cols if not c.startswith('onnx')][:200])
# check that obs match target npz
d0 = logs[0]
obs_cols = [f'onnx.session.in.obs[{i}]' for i in range(240)]
L = tg['length'][0]
o = d0[obs_cols].values[:L].astype(float)
print("obs match:", np.nanmax(np.abs(o - tg['obs'][0,:L])))
print(d0[['step','t','loop_t','policy_ran','hold_held','sent_arm_t','sent_arm_duration']].head(12))
```