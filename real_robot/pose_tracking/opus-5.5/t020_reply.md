HYPOTHESIS: Near the goal the policy dithers its arm targets at ~5 Hz (10-step period), and it does this in training too. In training the reference generator (tau 0.1 s, 8 rad/s²) filters the dither down to ±0.01 rad of joint motion. On the robot the controller sends `predict(0.2)`, the reference extrapolated 0.2 s toward the current dithering goal, at 10 Hz. That passes most of the dither to the real arm (sent wr1 swings ±0.15 rad, measured ±0.08 rad), and the policy reacts to the resulting fingertip motion, closing an unstable loop.

The chain printout was decisive. In training, wr1 actions oscillate with a ~10-step period (action 0.74–0.85), but the reference and joint move only ±0.01 rad. In the target, the reference generator state also barely moves (2.25–2.30). However, the commands actually sent alternate 2.11 → 2.44 → 2.11 → 2.40 → 2.21…, and the measured joint follows with ±0.08 rad and up to ±2 rad/s. So the extrapolation in `arm_ref_predict` bypasses the smoothing the policy relied on. Next I will test whether the dither is generated inside the network through its action-history feedback. I will take hold-phase observations, freeze the arm part of the observation, and iterate the policy feeding its own outputs back into act_hist. If the actions settle, the dither needs plant feedback. If they keep oscillating with a ~10-step period, there is an internal oscillator, and damping the action-history pathway is the natural fix.

```python
W = current_weights()
def fwd(obs): return policy_forward(W, obs)[-1]
AH = [F[f'act_hist{i}'] for i in range(10)]
def iterate_frozen(o0, n=60, Wd=None):
    Wd = W if Wd is None else Wd
    o = o0.copy(); acts=[]
    for i in range(n):
        a = np.clip(policy_forward(Wd, o[None])[-1][0], -3, 3)
        acts.append(a)
        hist = o[150:240].reshape(10,9); hist = np.vstack([hist[1:], a[None]])
        o[150:240] = hist.reshape(-1)
    return np.array(acts)
# check recorded consistency first
o = tr['obs'][1,:400]; a_rec = tr['actions'][1,:400]
print('recon err train', np.abs(np.clip(fwd(o),-3,3)-a_rec).max())
o = tg['obs'][1,:409]; a_rec = tg['actions'][1,:409]
print('recon err target', np.abs(np.clip(fwd(o),-3,3)-a_rec).max())
# check act_hist9 at step k equals action at k-1
print('act_hist9 vs prev action', np.abs(tr['obs'][1,1:400,F['act_hist9']]-tr['actions'][1,:399]).max())
for D,name,e,k in [(tr,'TR',1,200),(tr,'TR',2,250),(tr,'TR',4,250),(tg,'TG',1,200),(tg,'TG',2,200),(tg,'TG',5,200)]:
    acts = iterate_frozen(D['obs'][e,k])
    print(name,e,k,'wr1 seq', np.round(acts[:30,5],3))
    print('     el0 seq', np.round(acts[:30,2],3), ' last20 std per joint', np.round(acts[-20:,:6].std(0),3))
```