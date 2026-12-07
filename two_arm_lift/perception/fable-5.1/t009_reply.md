HYPOTHESIS: the target environment adds a constant +1 cm world-x bias and ~3 mm white noise to the observed pot position (and derived handle / gripper-to-handle fields); this displaces where robot0 closes its gripper relative to the true handle bar so the finger pads miss it, while robot1 is less affected.

My close-onset detector fired at step 0 because the fingers start partly closed and open first; I need the onset of closing after the gripper has been open (finger qpos falling from >0.037 to <0.033). I will redo the handle-frame analysis of the gripper position at that moment, for train and target, and also split the training grasps into successful vs failed closes to learn the geometric tolerance of the grasp (along the bar, across it, and in height). The expected confirmation is a systematic displacement of robot0's closing position in the target relative to the successful training closes.

```python
def close_onset(obs, rob, t_start=10):
    gq = obs[:, 65] if rob==0 else obs[:, 115]
    for t in range(t_start+3, 500):
        if gq[t] < 0.033 and gq[t-3] > 0.037:
            return t
    return -1
rows=[]
for s in range(100):
    o = tr['obs'][s]
    for rob in (0,1):
        t = close_onset(o, rob)
        if t<0: continue
        hp = o[t, 7:10] if rob==0 else o[t, 10:13]
        r = rel_in_pot_frame(o[t], rob, hp)
        ph = tr['phases'][s][:, 2+rob]
        grasped = ph[t:t+15].any()
        rows.append(dict(env='train', s=s, rob=rob, t=t, bar=r[0], across=r[1], z=r[2], grasp15=grasped, succ=tr['success'][s]))
for k,s in enumerate(seeds):
    o = tg['obs'][k]
    for rob in (0,1):
        t = close_onset(o, rob)
        if t<0: continue
        lo,hi = max(0,t-2), min(500,t+3)
        hp = (o[lo:hi, 7:10] if rob==0 else o[lo:hi, 10:13]).mean(0) - np.array([0.0099,-0.0002,-0.0001])
        r = rel_in_pot_frame(o[t], rob, hp)
        ph = tg['phases'][k][:, 2+rob]
        rows.append(dict(env='target', s=s, rob=rob, t=t, bar=r[0], across=r[1], z=r[2], grasp15=ph[t:t+15].any(), succ=tg['success'][k]))
df = pd.DataFrame(rows)
g = df.groupby(['env','rob','grasp15']).agg(n=('bar','size'), t=('t','median'), bar=('bar','mean'), bar_sd=('bar','std'), across=('across','mean'), across_sd=('across','std'), z=('z','mean'), z_sd=('z','std')).round(4)
print(g.to_string())
print(df[(df.env=='target')].round(3).to_string())
```