HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50, critically damped), so each action yields about 0.71 times the training joint speed and 0.5 times the static torque. On the harder door placements the force-starved turn takes about twice as long, the arm drifts into an unfamiliar posture, and the policy stops pushing with the shoulder before the latch at handle 1.13 rad.

My last reply had no HYPOTHESIS line, so this is the same block with the required header.

Run 46 showed that latency-driven oscillation is present in all target episodes but is smaller in failures (0.17 vs 0.22). Failures instead have the slowest turns: 98 steps versus 79 for successes and 49 in training. Their matched training episodes were also the slowest. So the cause looks like an effort deficit, not instability.

Before designing an output-strength edit, I need the contact geometry. This run prints handle and end-effector positions, their offset and the hand orientation across handle angles for a training episode, a target success and a target failure. It also measures how the handle site moves per radian of turn. If the hand moves with the handle site in training but falls further below it in the failure, the hand is losing its push on the lever, which supports the force-deficit picture.

```python
def geo(O, e, label):
    print(f'--- {label} ep{e}: hq | handle_pos | eef_pos | h2e | eef_quat')
    for h in [0.02, 0.3, 0.6, 0.9, 1.0, 1.08]:
        t = first(O[e,:,13] > h)
        if t < 0: continue
        print(f'{h:4.2f} t={t:3d} hp={np.round(O[e,t,3:6],3)} eef={np.round(O[e,t,49:52],3)} h2e={np.round(O[e,t,10:13],3)} q={np.round(O[e,t,52:56],2)}')
geo(O_tr, 4, 'train'); geo(O_tg, 3, 'tg succ'); geo(O_tg, 4, 'tg fail')
d = []
for e in [e for e in range(100) if S_tr[e]]:
    ta=first(O_tr[e,:,13]>0.2); tb=first(O_tr[e,:,13]>1.0)
    d.append((O_tr[e,tb,3:6]-O_tr[e,ta,3:6])/(O_tr[e,tb,13]-O_tr[e,ta,13]))
print('train d(handle_pos)/d(hq) mean', np.round(np.mean(d,0),4))
```