HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out; handle-to-rim geometry unchanged). The policy's descent starts only 5.1 cm (not 7.9 cm) above the handle and proceeds on its usual schedule, so the inboard fingertip of the open gripper lands on the pot rim before the gripper is over its grasp corner (stall, no grasp). Separately, the absolute hold height leaves the bottom marginal.

The pad positions identify the obstacle. At the target stalls, one finger pad sits at out ≈ −7.4…−10.3 cm with height +1.5…+3 cm relative to the handle bar, right over the pot wall (which spans out −8.5…−9.5). So the inboard fingertip is resting on the rim, which is now 2.8 cm higher. Training grasps straddle the outer-bar/side-bar corner (pads at out ≈ −0.7, lat ≈ −1.7 for robot0, lat ≈ −4.5 for robot1). Because the handle-to-rim geometry is the same in both pots, what matters is the relative path. To calibrate a collision criterion I'll measure the inboard-pad height while it crosses the rim zone (out −10.5…−7.5) in training approaches, target successes and target failures. A clear gap (e.g. training ≥ 4 cm, failures ≈ 2 cm) would give a criterion for judging edits in model rollouts.

```python
def rim_crossing_stats(O, r, s1=60):
    pads = pads_potframe(O[:, :s1], r)*100  # (E,T,2,3)
    inner = pads[..., 0] .argmin(-1)  # pad with smaller out
    E,T = pads.shape[:2]
    ip = np.take_along_axis(pads, inner[...,None,None].repeat(3,-1), axis=2)[:,:,0]  # (E,T,3)
    inrim = (ip[...,0] > -10.5) & (ip[...,0] < -7.5)
    minh = np.where(inrim, ip[...,2], np.inf).min(1)
    first = np.where(inrim.any(1), inrim.argmax(1), -1)
    return minh, first
for nm, O_ in [('train', Otr), ('tg succ', To[S]), ('tg fail', To[~S])]:
    for r in [0,1]:
        mh, fs = rim_crossing_stats(O_, r)
        print(nm, 'robot', r, 'min inner-pad height over rim zone (cm) pct 10/50/90:', np.percentile(mh[np.isfinite(mh)],[10,50,90]).round(1) if np.isfinite(mh).any() else None,
              ' frac eps entering rim zone', np.isfinite(mh).mean().round(2))
mh0, _ = rim_crossing_stats(To, 0); mh1,_ = rim_crossing_stats(To, 1)
print('per target ep (seed, success, robot0 minh, robot1 minh, grasp0 first, grasp1 first):')
for e in range(20): print(tseeds[e], S[e], mh0[e].round(1), mh1[e].round(1), tg['phase_first_step'][e,2], tg['phase_first_step'][e,3])
```