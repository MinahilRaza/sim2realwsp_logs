HYPOTHESIS: The robot's control loop sends the arm command only every 5th policy step (10 Hz) as a 0.2 s trajectory through a blocking SDK call, so the arm responds much later and more slowly than the 0.04 s delay of the training rollouts, and the policy then oscillates around goals it reaches.

The logs confirm the send rate: a new arm command every 5 steps, about 108 ms apart (up to 146 ms), each with a 0.2 s duration. The loop itself runs at a median of 20.5 ms but a mean of about 21.9 ms, because roughly one step in five (the send step) takes about 30 ms, so the policy runs about 9% slower than the 50 Hz it was trained at. The hold gate never latched in any target rollout (held fraction 0.0), even though goals 1-3 get near and hold early. Next I will look at what the fingertip does after arrival: the distance and speed over time for the target rollouts against training rollouts 0-3, and how often the training rollouts latch the hold gate. A sustained oscillation in the target rollouts where training settles and latches would confirm the failure mode.

```python
OF = OBS_FIELDS
def sl(name): return OF[name]
print({k: (v.start, v.stop) for k, v in OF.items()})

def dist_speed(obs):
    # hist5 is the current frame: slices inside the 23-frame
    base = 12 + 5*23
    err5 = obs[..., base+17:base+20]
    tipv = obs[..., base+20:base+23]
    return np.linalg.norm(err5, axis=-1)/5.0, np.linalg.norm(tipv, axis=-1)

dT, vT = dist_speed(T['obs']); dR, vR = dist_speed(R['obs'])
LT = T['length']; LR = R['length']

def summarize(d, v, L, k, tail=50):
    n = int(L[k]); n8 = min(n, 400)
    w = slice(n8-tail, n8)
    return dict(len=n, d0=d[k,0], dmin=np.nanmin(d[k,:n8]), d_end_mean=d[k,w].mean(), d_end_max=d[k,w].max(),
                v_end_mean=v[k,w].mean(), v_end_max=v[k,w].max())
print('--- TARGET ---')
print(pd.DataFrame([dict(k=k, goal=int(T['goal_id'][k]), chain=int(T['chain'][k]), **summarize(dT, vT, LT, k)) for k in range(20)]).round(3).to_string())
print('--- TRAIN 0-7 ---')
print(pd.DataFrame([dict(k=k, goal=int(R['goal_id'][k]), succ=bool(R['success'][k]), **summarize(dR, vR, LR, k)) for k in range(8)]).round(3).to_string())
hh = R['hold_held']
print('train hold_held: fraction of rollouts that latch', np.mean(np.nansum(hh,axis=1)>0), ' median first latch step',
      np.median([np.where(hh[k]==1)[0][0] for k in range(100) if np.nansum(hh[k])>0]))
print('train fails:', np.where(~R['success'])[0], R['end_reason'][~R['success']])
```