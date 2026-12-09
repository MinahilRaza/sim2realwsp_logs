HYPOTHESIS: The target controller limits the base velocity command to ±0.15 per axis, half the training range of 0.3, so the policy's base motions are attenuated or saturated, which slows pushing and turning and leads to circling and long settle times.

The logs have every stage of the command path. Now I'll quantify each stage across all 16 target rollouts: whether cmd_vel equals clip(act_vel, ±0.15), how vel_target, vel_smoothed and sdk_sent_vel relate to cmd_vel, and how the measured lin_vel_b and ang_vel_b track the sent command. I'll check the same chain in training: vel_command vs walk_cmd_vel vs base velocity. The share of steps where |act_vel| > 0.15 tells me how often the limit is active. If the clip is pervasive and the robot tracks the sent command faithfully, the limit is the key difference. If the tracking gain or delay also differs, the problem is wider.

```python
import numpy as np
def cols(df, base, n): return df[[f'{base}[{i}]' for i in range(n)]].to_numpy()
rows=[]
for k,(p,c) in enumerate(zip(P,C)):
    av = cols(p,'act_vel',3); cv = cols(c,'cmd_vel',3); vt = cols(c,'wrapper_out.vel_target',3)
    vs = cols(c,'wrapper_out.vel_smoothed',3); sv = cols(c,'sdk_sent_vel',3)
    lv = cols(c,'lin_vel_b',3); w = cols(c,'ang_vel_b',3)
    clipdiff = np.nanmax(np.abs(np.clip(av,-0.15,0.15)-cv))
    sat = np.mean(np.abs(av)>0.15+1e-6,axis=0)
    rows.append(dict(k=k, n=len(p), clipdiff=clipdiff, sat_vx=sat[0], sat_vy=sat[1], sat_wz=sat[2],
                     vt_cv=np.nanmax(np.abs(vt-cv)), vs_vt=np.nanmean(np.abs(vs-vt)), sv_vs=np.nanmean(np.abs(sv-vs)),
                     dt=np.nanmedian(np.diff(p.t)), arm_locked=c.arm_locked.mean(), arm_hold=c.arm_hold.mean()))
print(pd.DataFrame(rows).round(3).to_string())
T = np.load('/data/train_rollouts.npz', allow_pickle=True); G = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(T.files); print(G.files)
vc = T['vel_command']; wc = T['walk_cmd_vel']
m = ~np.isnan(vc[...,0])
print('train |vel_command|>0.15 frac', np.mean(np.abs(vc[m])>0.15+1e-6,axis=0))
print('train walk_cmd vs vel_cmd mean abs diff', np.nanmean(np.abs(wc[m]-vc[m]),axis=0), 'max |walk|', np.nanmax(np.abs(wc[m]),axis=0))
```