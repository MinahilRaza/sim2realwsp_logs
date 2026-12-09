HYPOTHESIS: The target base velocity path has a ±0.15 cap (trained ±0.3) and an extra delay of about 7 (vx), 15 (vy) and 4 (wz) steps, from wrapper smoothing, the ~9 Hz SDK update and the real walking controller. Commanded velocities therefore arrive smaller and later than the policy expects, and its closed-loop pushing oscillates and overshoots instead of converging.

The stage-by-stage lags show cmd→measured lags of 12/20-22/7-9 steps in the target versus 5/5-6/1-5 in training. The extra delay comes from wrapper smoothing (~5 steps), the SDK stage (~3) and the real walking controller, which is slow especially sideways (~15-17). The unclipped gain is close to 1, so apart from the cap the robot follows commands faithfully but late. The arm path shows no target-specific difference: target arm offsets are small, and the training el0 offset is an artefact of joint-range limits that I will check separately via obs. Next I will step through target rollout 15 (training success in 4 s, target 60.8 s) at 0.5 s resolution, with corner error, box speed, raw commands and measured velocity. That should show the failure mechanism. If the box is repeatedly pushed past the goal and then corrected in alternating directions, delay-induced overshoot is confirmed. If the robot instead pushes slowly in a consistent direction, the cap alone explains the slowness.

```python
k=15; p=P[k]; c=C[k]
tt=p['t'].values-p['t'].values[0]
raw=arr(p,'raw',8); cv=arr(c,'cmd_vel',3); lv=arr(c,'lin_vel_b',3); av=arr(c,'ang_vel_b',3)
ph = tg['phases'][k,:len(p)]
o = arr(p,'obs',46)
idx = np.arange(0, len(p), 25)
df = pd.DataFrame({'t':tt[idx].round(1),'cmax':p['corner_max'].values[idx].round(3),'gd':p['goal_dist'].values[idx].round(3),'yawerr':p['yaw_err_deg'].values[idx].round(1),
   'near':ph[idx,0].astype(int),'atg':ph[idx,2].astype(int),
   'bx':p['box_pos[0]'].values[idx].round(3),'by':p['box_pos[1]'].values[idx].round(3),
   'a0':raw[idx,0].round(2),'a1':raw[idx,1].round(2),'a2':raw[idx,2].round(2),'a3':raw[idx,3].round(2),'a4':raw[idx,4].round(2),'a5':raw[idx,5].round(2),'a6':raw[idx,6].round(2),'a7':raw[idx,7].round(2),
   'mvx':lv[idx,0].round(2),'mvy':lv[idx,1].round(2),'mwz':av[idx,2].round(2),
   'e2b':[np.round(o[i,19:22],2).tolist() for i in idx]})
print(df.head(70).to_string())
```