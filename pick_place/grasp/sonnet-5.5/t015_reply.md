HYPOTHESIS: The target gripper's fingers move ~2.5x slower, and the policy's timed open-loop gripper routine misfires at both ends. At grasp it lifts before the fingers reach the carton. At release it opens "on the fly" while still carrying the hand in -x, so the slowly opening fingers release the carton only after it has passed the compartment's x = -0.095 edge, and it falls outside.

Seed 4 in the target confirms the second failure mode.
- The carton is held at z ≈ 1.02 and carried through the compartment (carry phase steps 201-225).
- The policy starts opening at step ~231 (carton x = -0.092) while the hand keeps moving to x = -0.15 to -0.18.
- The gap stays at 0.040-0.041 until step 243, then opens over ~12 steps. The carton drops from x = -0.167, outside the compartment and even outside the bin (z 0.02 means it fell to the floor).

In training the release presumably happens within ~2 steps of the open command, so the carton drops into the compartment. I'll compare the release in training seed 4 and across all training episodes: where the carton is (x, y) when the open command starts versus where it lands, and the per-step hand velocity at release. I'll compare that with the target episodes. If training releases also happen on the move (hand moving in -x with drop points ~1-2 cm further), and the target delay of ~10 steps adds ~5-8 cm of travel, the release mistiming is confirmed as the same speed cause.

```python
def release_info(o, a, P):
    # first step after carry where open command sustained (a7<0 for 2 steps) while grasp holds
    car = np.where(P[:,3])[0]
    if len(car)==0: return None
    for t in range(car[0], 495):
        if a[t,7]<0 and a[t+1,7]<0 and P[t,1]:
            # release step: first step after t where grasp is false
            rel = t+np.argmax(~P[t:,1])
            land = rel+ np.argmax(np.abs(o[rel:,9]-o[min(rel+30,499),9])<1e-3) if rel<480 else rel
            v = (o[t,49:52]-o[t-1,49:52])
            return dict(open=t, rel=rel, delay=rel-t, milk_at_open=np.round(o[t,7:10],3), milk_at_rel=np.round(o[rel,7:10],3), milk_final=np.round(o[-1,7:10],3), eef_vel_mm=np.round(v*1000,1))
    return None
print('TRAIN')
D=[]
for k in range(100):
    r=release_info(tr['obs'][k],tr['actions'][k],tr['phases'][k])
    if r: D.append(r)
    if r and k in seeds[:12]: print(k, int(tr['success'][k]), r)
print('train delay open->release: median', np.median([d['delay'] for d in D]), 'p90', np.percentile([d['delay'] for d in D],90), 'n', len(D))
print('train x at open median', np.median([d['milk_at_open'][0] for d in D]).round(3), 'eef vel x,y median mm/step', np.median([d['eef_vel_mm'] for d in D],0))
print('TARGET')
for i,s in enumerate(seeds):
    r=release_info(obs_t[i],act_t[i],tg['phases'][i])
    if r: print(s, int(tg['success'][i]), r)
```