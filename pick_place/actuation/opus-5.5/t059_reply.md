HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel readings (arm feedback and the "still travelling → keep the gripper open" cue). The delay also turns harmless tentative closing pulses into near-full closes, so the gripper narrows below carton width above the carton.

Over 100 initial states in the target-plant probe, recalibrating joint_vel monotonically cuts narrow arrivals: 57 (orig) → 27 (×1.4) → 21 (×1.6) → 16 (×1.9). Lateral misalignment at arrival is lowest at ×1.4 (28 with >3 cm, orig 55) and rises again at ×1.6/×1.9 (43/69), so there is a real trade-off. The finger-position predictor adds a little on top of ×1.4 (min-opening <50 mm: 39 → 26), while gqvel×2 and acc add nothing. "Opening at arrival" is a crude proxy, so I need one closer to what decides success: where the hand is when the fingers first reach 55 mm (near carton width). Good means the fingertips are already around the carton (rel z < 7.5 cm) and laterally aligned (< 2.5 cm). I will first calibrate this proxy on the recorded rollouts against actual outcomes (success, pre-grasp topple). I will then extend the probe past arrival to that closure point for the main candidates on both plants. If the proxy separates recorded successes from topples, its ranking of candidates is trustworthy. If not, I will need a different criterion.

```python
def rec_closure(obs, ph, n):
    out = []
    for e in range(n):
        op = opening(obs[e]); relz = (obs[e, :, 51] - obs[e, :, 9]) * 100
        lat = np.linalg.norm(obs[e, :, 49:51] - obs[e, :, 7:9], axis=1) * 100
        tl = np.array([tiltdeg(obs[e, t]) for t in range(500)])
        pk = int(np.argmax(op[:150])); t55 = np.where(op[pk:] < 55)[0]
        if len(t55) == 0: out.append([np.nan, np.nan, np.nan]); continue
        t = pk + t55[0]
        out.append([relz[t], lat[t], tl[:t + 20].max()])
    return np.array(out)
rc_tg = rec_closure(obs_tg, ph_tg, 20); rc_tr = rec_closure(obs_tr, ph_tr, 100)
for nm_, rc, succ in [('target', rc_tg, tg['success']), ('train', rc_tr, tr['success'])]:
    good = (rc[:, 0] < 7.5) & (rc[:, 1] < 2.5)
    print('%s: proxy good %d/%d; success rate | good %.2f (n=%d) | bad %.2f (n=%d); topple(<t55+20 tilt>30) | good %.2f | bad %.2f' % (
        nm_, good.sum(), len(rc), succ[good].mean(), good.sum(), succ[~good].mean(), (~good).sum(),
        (rc[good, 2] > 30).mean(), (rc[~good, 2] > 30).mean()))
    hi = rc[:, 0] >= 7.5
    print('    by relz only: success | relz<7.5 %.2f (n=%d) | relz>=7.5 %.2f (n=%d)' % (succ[~hi].mean(), (~hi).sum(), succ[hi].mean(), hi.sum()))
print('target per ep relz55, lat55, tilt, success:\n', np.c_[rc_tg[:, :2], rc_tg[:, 2].round(0), tg['success']])
```