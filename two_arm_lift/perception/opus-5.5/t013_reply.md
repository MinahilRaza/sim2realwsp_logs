HYPOTHESIS: The corrupted pot-position sensor (+1 cm x bias, σ≈2.9 mm noise) causes two failure modes. During the approach it pushes robot0 into poses where it never closes. During the lift it perturbs the gripper commands, which control the grip force through the finger set point and in training already hover near the opening threshold at times, so a hand releases and the pot drops.

Seed 12 shows the second mode. Both hands grasp and the pot reaches 7.5 cm at t=105. Then robot0's gripper command falls to -1.0 by t=130: the hand opens, the pot falls to about 2 cm and tilts to 29-33°, and it never recovers. In the matched training episode the command also dips to 0.00 at t=105 but recovers to 0.5-1.0 and the pot is held at 14 cm. From the finger regression, the finger set point is about 0.026 - 0.0207·cmd m. With the fingers stopped by the handle at about 0.017 m, the squeeze only appears for cmd above about 0.4, so small command dips weaken the grip a lot. Next I will look at seed 12, t=95-135, step by step: robot0's raw gripper command against the bias-removed and the bias+noise-removed commands, plus the true height and tilt. That shows whether the release was triggered by the corruption or by a state that had already gone wrong.

```python
i=list(seeds_tg).index(12); o=tg['obs'][i]; a=tg['actions'][i]; ph=tg['phases'][i]
a_db = act(clean_obs(o, smooth=False)); a_cl = act(clean_obs(o))
ts=list(range(96,136,2))
df=pd.DataFrame({'t':ts,'raw':a[ts,7].round(2),'deb':a_db[ts,7].round(2),'clean':a_cl[ts,7].round(2),
                 'f0':(o[ts,65]*100).round(2),'gr0':ph[ts,2].astype(int),'e':((o[ts,2]-0.87)*100).round(1),'tilt':pot_tilt(o[ts,3:7]).round(1),
                 'd0':(np.linalg.norm(o[ts,13:16]-B,axis=1)*100).round(1), 'noise_mm':(np.linalg.norm(o[ts,0:3]-uniform_filter1d(o[:,0:3],9,axis=0)[ts],axis=1)*1000).round(1)})
print(df.T.to_string())
# same window in train seed 12
o2=tr['obs'][12]; a2=tr['actions'][12]
print('train seed12 g0cmd t96-136:', a2[96:136:2,7].round(2))
print('train seed12 e_cm:', ((o2[96:136:4,2]-0.87)*100).round(1))
```