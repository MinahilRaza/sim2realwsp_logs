HYPOTHESIS: the target environment adds a constant +1 cm world-x bias and ~3 mm white noise to the observed pot position (and derived handle / gripper-to-handle fields); this displaces where robot0 closes its gripper relative to the true handle bar so the finger pads miss it, while robot1 is less affected.

Before contact the bias changes the actions only modestly (rms ≤0.15 on a ±1 scale, mostly robot0 joints 0 and 2 and robot1 joints 0, 2, 4) and the noise even less (rms ≈0.03), so the failure must arise in the fine positioning/grasp phase. I will now measure where each gripper is relative to the true handle, expressed in the pot frame (along-bar, across-bar, vertical), at the moment the fingers start closing, in training (100 episodes, with grasp outcome) and in the target (true handle estimated as bias-corrected observation smoothed over 5 steps). If the target robot0 closes systematically shifted (e.g. too high or off the bar end) compared with training grasps that succeeded, the mechanism is confirmed and the direction of the shift tells me which input pathway to correct.

```python
def rotz(yaw):
    c,s=np.cos(yaw),np.sin(yaw); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def close_onset(obs, rob, thr=0.035):
    gq = obs[:, 65] if rob==0 else obs[:, 115]
    idx = np.where(gq < thr)[0]
    return int(idx[0]) if len(idx) else -1
def rel_in_pot_frame(o, rob, handle_pos):
    eef = o[54:57] if rob==0 else o[104:107]
    yaw = yaw_from_quat(o[3:7])
    return rotz(yaw).T @ (eef - handle_pos)   # eef relative to handle, pot frame
def yaw_from_quat(q):
    x,y,z,w = q; return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
rows=[]
for s in range(100):
    o = tr['obs'][s]
    for rob in (0,1):
        t = close_onset(o, rob)
        if t<0: continue
        hp = o[t, 7:10] if rob==0 else o[t, 10:13]
        r = rel_in_pot_frame(o[t], rob, hp)
        grasped = tr['phase_first_step'][s][2+rob]
        rows.append(dict(env='train', s=s, rob=rob, t=t, bar=r[0], across=r[1], z=r[2], grasp_within10=(grasped>=0 and grasped-t<=10), succ=tr['success'][s]))
for k,s in enumerate(seeds):
    o = tg['obs'][k]
    for rob in (0,1):
        t = close_onset(o, rob)
        if t<0: continue
        lo,hi = max(0,t-2), min(500,t+3)
        hp = o[lo:hi, 7:10].mean(0) if rob==0 else o[lo:hi, 10:13].mean(0)
        hp = hp - np.array([0.0099,-0.0002,-0.0001])
        r = rel_in_pot_frame(o[t], rob, hp)
        grasped = tg['phase_first_step'][k][2+rob]
        rows.append(dict(env='target', s=s, rob=rob, t=t, bar=r[0], across=r[1], z=r[2], grasp_within10=(grasped>=0 and grasped-t<=10), succ=tg['success'][k]))
df = pd.DataFrame(rows)
pd.set_option('display.width',200)
print(df.groupby(['env','rob']).agg(n=('bar','size'), t=('t','median'), bar_mean=('bar','mean'), bar_std=('bar','std'), across_mean=('across','mean'), across_std=('across','std'), z_mean=('z','mean'), z_std=('z','std'), grasp10=('grasp_within10','mean')).round(4))
print(df[(df.env=='target')&(df.rob==0)].round(3).to_string())
```