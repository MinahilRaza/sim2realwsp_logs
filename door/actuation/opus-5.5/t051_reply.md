Oscillation does not explain the failures.

- **Oscillation is target-wide.** During the turn the 6–12-step oscillation is 5–10 times larger in all target episodes than in training (action band std about 0.2 vs 0.03).
- **Failures oscillate less.** Failing episodes average 0.17, successes 0.22, and oscillation amplitude correlates slightly negatively with posture drift (r about −0.27 on q1).
- **Failures are slower.** The turn from handle 0.3 to 1.0 takes 98 steps in failures, 79 in successes and 49 in training. The matched training episodes of the failures were also the slow ones (about 55 vs 46 steps), so these door placements are intrinsically harder to turn.

This points to a force/effort deficit, not a stability problem. A quick servo calculation (my assumption: robosuite sets target = q + 0.05a each step, so the controller behaves like acceleration = kp·0.05·a − kd·v) gives steady free-space joint speed proportional to kp/kd = sqrt(kp)/2. That is 0.71 times training for kp 25, which matches the measured 0.65–0.73. Static contact torque is kp·0.05·a, so 0.5 times training. Harder doors therefore turn about 1.6–2 times slower and drift into postures where the policy gives up.

Before designing an output-strength edit, I need the contact geometry: is the hand pushing the lever down or up, and is it sliding along it? Next I will print handle and end-effector positions and the handle-to-end-effector offset across handle angles for a training episode, a target success and a target failure.

```python
def geo(O, e, label):
    print(f'--- {label} ep{e}: hq | handle_pos | eef_pos | h2e | eef_quat')
    for h in [0.02, 0.3, 0.6, 0.9, 1.0, 1.08]:
        t = first(O[e,:,13] > h)
        if t < 0: continue
        print(f'{h:4.2f} t={t:3d} hp={np.round(O[e,t,3:6],3)} eef={np.round(O[e,t,49:52],3)} h2e={np.round(O[e,t,10:13],3)} q={np.round(O[e,t,52:56],2)}')
geo(O_tr, 4, 'train'); geo(O_tg, 3, 'tg succ'); geo(O_tg, 4, 'tg fail')
# handle-site motion per rad of handle (train, all successes): is the site on the lever?
d = []
for e in [e for e in range(100) if S_tr[e]]:
    ta=first(O_tr[e,:,13]>0.2); tb=first(O_tr[e,:,13]>1.0)
    d.append((O_tr[e,tb,3:6]-O_tr[e,ta,3:6])/(O_tr[e,tb,13]-O_tr[e,ta,13]))
print('train d(handle_pos)/d(hq) mean', np.round(np.mean(d,0),4))
```