HYPOTHESIS: The target environment's arm controller is both delayed and softer: every action takes effect 2 control steps late, and the joint stiffness is about halved (kp ≈ 20-24 instead of 50, still about critically damped). The arm therefore responds later and more weakly than the policy learned to expect. That slows every phase and destabilises the policy's fast loops (period-6 oscillation of the joint and gripper commands), so the carton gets toppled or the grasp is lost.

The stale-goal model fits exactly as well as the relative delayed-action model, but it also needs kp ≈ 17-22. So the lower stiffness is real and not an artefact of how the delay is implemented. Two plant changes act together: 2 steps of extra dead time, and roughly half the joint response per action (steady speed for a sustained full action about 0.12 rad/s instead of 0.17 rad/s, and a slower settling). To choose a fix I need to see the failure geometrically: does the hand overshoot past the carton, descend too early, or arrive with the fingers closing? For target episode 2 (topple at step 62) and the matched training episode 2 (grasp at 53), I'll print the hand position relative to the carton in the world frame, the finger opening, a7, and the hand's speed around the critical steps. A target hand that arrives at a different relative position (lower, offset, or still moving fast) with the fingers narrower than the carton would confirm that the slower, delayed plant spoils the approach geometry.

```python
def approach_trace(obs, act, e, ts):
    rel = obs[e,:,49:52] - obs[e,:,7:10]   # eef - milk (world)
    g = (obs[e,:,60]-obs[e,:,61])*1000
    sp = np.r_[0, np.linalg.norm(np.diff(obs[e,:,49:52],axis=0),axis=1)]*1000
    for t in ts:
        print(f'  t{t:3d} rel(cm) {np.round(rel[t]*100,1)} open {g[t]:4.0f}mm  a7 {act[e,t,7]:+.2f}  speed {sp[t]:.1f}mm/st  tilt {tilt(obs[e:e+1])[0,t]:.2f}')
print('TRAIN ep2'); approach_trace(obs_tr, act_tr, 2, range(30,62,2))
print('TARGET ep2'); approach_trace(obs_tg, act_tg, 2, range(30,66,2))
```