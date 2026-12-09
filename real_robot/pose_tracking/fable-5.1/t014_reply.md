HYPOTHESIS: the policy drives a 4.6 Hz limit cycle on the real robot; since velocity sensing matches training, the destabilizing difference is probably in other observation channels (body velocity/gravity/height, gripper angle) or in the plant's dead time

The kernel died from memory (20 full-width dataframes plus stacked observations), so I reload more economically: only the environment columns of the robot logs as float arrays, and I write the findings so far to /work/notes.md. Then I repeat the observation-distribution comparison between target and training rollouts (means, stds, and step-to-step noise per group). Confirmation of the observation-channel hypothesis would be a channel with a clearly different distribution on the robot; otherwise the actuator dead time remains the main suspect.

```python
import numpy as np, pandas as pd, glob, os, gc
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
tr = {k: tr[k] for k in tr.keys()}; tg = {k: tg[k] for k in tg.keys()}
J = ['sh0','sh1','el0','el1','wr0','wr1']
env_cols = ['t','loop_t','err','dist_tip_goal','hold_held','sent_arm_t','meas_height'] + \
    [f'arm_q[{j}]' for j in range(7)] + [f'arm_qd[{j}]' for j in range(7)] + \
    [f'arm_ref_q[{j}]' for j in range(6)] + [f'arm_ref_v[{j}]' for j in range(6)] + [f'arm_ref_goal[{j}]' for j in range(6)] + \
    [f'arm_ref_desired[{j}]' for j in range(6)] + [f'policy_arm_des[{j}]' for j in range(6)] + [f'sent_arm[{j}]' for j in range(6)] + \
    [f'tip_b[{j}]' for j in range(3)] + [f'current_target_b[{j}]' for j in range(3)] + [f'lin_vel_b[{j}]' for j in range(3)] + [f'ang_vel_b[{j}]' for j in range(3)] + \
    [f'quat_wxyz[{j}]' for j in range(4)] + [f'position[{j}]' for j in range(3)] + [f'onnx.session.out.actions[{j}]' for j in range(9)]
files = sorted(glob.glob('/data/robot_logs/policy_debug_*.csv'))
logs = []
for f in files:
    df = pd.read_csv(f, usecols=env_cols, low_memory=False)
    logs.append({c: pd.to_numeric(df[c], errors='coerce').values.astype(np.float64) for c in env_cols})
    del df; gc.collect()
print("loaded", len(logs))
notes = """# Notes (WSP Spot pose-reach, real robot target)
## Setup facts
- Robot: wrapper = same filter(0.5)+ref gen (1.2 rad/s, 8 rad/s^2, tau 0.1) as training, NO explicit 0.04 s delay; arm cmd sent every 5th step (10 Hz)
  as single-point 0.2 s trajectory of ref predicted 0.2 s ahead. Loop median 20 ms, p95 ~41 ms. Hold gate never latched in target (hold_frac 0).
- Step test (0.08 rad wr0 steps): dur 0.2 -> t10=0.07 t50=0.13 t90=0.20 s; dur 0.1 -> t50=0.08 t90=0.11. Training path model (0.04 delay+tau .1) t90=0.31 s.
- Real joint tracks wrapper ref with lag 0-6 steps, RMS 0.01-0.05 rad (train: 1-2 steps, 0.005-0.015). Velocity sensing OK (qd = d/dt q, gain .9, lag 0) both envs.
## Failure picture (run 9-11)
- Goal 0 (1.25,0,0.85): never near in target (dmin 0.064-0.075) AND fails in training too (train r0 dmin 0.069). Policy settles short.
- Goals 1-3: target reaches dmin 0.012-0.04 at step ~40-130, then 4.6 Hz limit cycle: tip speed 0.3-0.8 m/s in final window, dist 0.04-0.07.
  Training same goals: settle at d=0.040-0.049 (!marginal) with speed <0.1.
- Oscillation ORIGINATES in policy output: wr1 des std 0.38 rad -> filtered .28 -> ref .058 -> q .067 (steps 150+ of target r1). Train a5 std .025 vs target .136.
- Body actions near goal: pitch +1.5, height -2 (saturated) in both envs; body frozen.
"""
open('/work/notes.md','w').write(notes)
# observation distribution comparison, using fewer rows (every 2nd step) to save memory
groups = {'base_lin_vel':slice(0,3),'base_ang_vel':slice(3,6),'proj_grav':slice(6,9),'body_pose':slice(9,12),
          'arm_q_rel':OBS_FIELDS['hist5_arm_q_rel'],'arm_qd':OBS_FIELDS['hist5_arm_qd'],'target_b':OBS_FIELDS['hist5_target_b'],
          'err5':OBS_FIELDS['hist5_err5'],'tip_vel':OBS_FIELDS['hist5_tip_vel']}
def stack_obs(data, sl):
    return np.concatenate([data['obs'][e,:data['length'][e], sl] for e in range(len(data['length']))])
def stack_diff(data, sl):
    return np.concatenate([np.diff(data['obs'][e,:data['length'][e], sl],axis=0) for e in range(len(data['length']))])
for g,s in groups.items():
    A = stack_obs(tg,s); B = stack_obs(tr,s)
    print(f"{g:12s} tgt mean {np.round(A.mean(0),3)} std {np.round(A.std(0),3)}")
    print(f"{'':12s} trn mean {np.round(B.mean(0),3)} std {np.round(B.std(0),3)}")
    if g in ('base_lin_vel','base_ang_vel','proj_grav','body_pose','arm_qd','tip_vel','arm_q_rel'):
        dA = stack_diff(tg,s); dB = stack_diff(tr,s)
        print(f"{'':12s} step-diff std tgt {np.round(dA.std(0),3)} trn {np.round(dB.std(0),3)}")
```