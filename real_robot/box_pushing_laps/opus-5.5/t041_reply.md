HYPOTHESIS: The ±0.15 per-axis velocity clip on the robot (training passes up to 0.3) halves the saturated primary motion (strafe or turn) but leaves the unsaturated corrective components (mostly vx, sometimes wz) at full size. The policy's distance and heading corrections are therefore about 1.65-2x too strong relative to its circling motion; with 2-4 times more latency, this over-correction makes it lose contact, strike the box with the hand, overshoot the goal yaw and circle back and forth.

The distortion is systematic. In distorted steps the unsaturated component is inflated about 1.65x relative to the overall speed, and in 83% of them it is vx, i.e. the forward/back motion the policy uses to keep its distance from the box while strafing around it. Example: intended (-0.126, -0.30, +0.088) is executed as (-0.126, -0.15, +0.088), so the distance and heading corrections are doubled relative to the strafe. That is a doubled loop gain on exactly the corrective axes, and with the longer latency it produces the overshoots seen. The cause-level fix makes the policy act within the new velocity range with its intended proportions. I'll scale the three velocity output rows of W3/b3 by 0.15/0.3 = 0.5, and scale the last_action velocity input columns of W0 by 2, so the policy's self-feedback sees the same internal values as before. I'll first write my findings to /work/notes.md, then save this edit and verify it offline. The check: on all recorded states (with last_action rescaled as it would be under the edit), the edited network must output exactly 0.5× the original velocity outputs and identical arm outputs, so the executed twist equals half the intended training twist (0% direction distortion vs 58% now).

```python
notes = """# Notes: Spot push-box, real-robot target (spb)

## Diagnosis (runs 1-40)
- Target: 15/16 success but median laps ~2 (train median 0.72); settle phase (first at_goal->success) up to 311 s; push phases 13-106 s.
- Observation built correctly on robot (all fields match logged signals exactly, run 12).
- Command path differences (runs 6-8):
  * controller velocity limit 0.15 per axis (terminal log 'limit [0.15,0.15,0.15]'); cmd_vel == clip(act_vel, +-0.15) exactly. Train passes up to ~0.33.
  * extra latency: cmd->measured lag vx 12, vy ~22, wz 8 steps (train 5, 6, 3); arm-control smoothing 5 + SDK 10 Hz send 3 steps; Spot gait vy lag ~17.
  * tracking gain ~1 in both.
- Arm: sh1 reaches only ~0.28 rad (train ~0.40) for same saturated cmd; body pose cmd = 0 (level body; train pitched ~5 deg nose-up).
  Policy insensitive to these input shifts (gravity, sh1, box tilt, ee_z): mean|da|<=0.04, sign flips <=2% (runs 21, 31). Forearm horizontal reach same (+1 cm).
- Behaviour: target yaw-error sign reversals 3-11/run vs 0 in train successes; circling ~50% CW vs 19% (run 28).
  Kicks with near=0, slow arm, arm swung left+extended mode 4x more frequent (runs 36-37).
- Policy is near bang-bang: |raw| vy~4, wz~2.5; self-feedback via last_action gain 0.5-0.9 (smoothing, stable, same both envs; run 38).
- KEY: per-axis clip distorts executed twist >10 deg in 58% of target steps (run 39); unsaturated component inflated ~1.65x
  relative to saturated ones, vx in 83% of cases (run 40) -> corrective (distance/heading) loop gain ~doubled + longer latency -> overshoot.

## Fix A (cause-level output rescale)
- W3[0:3], b3[0:3] *= 0.5 (= 0.15/0.3); W0[:,34:37] *= 2 (last_action vel inputs, keeps internal state identical).
- => executed cmd = 0.5 * intended training cmd exactly, direction preserved; effective latency halved in dilated time.
"""
open('/work/notes.md','w').write(notes)
W3=load_original('W3').copy(); b3=load_original('b3').copy(); W0=load_original('W0').copy()
W3[0:3]*=0.5; b3[0:3]*=0.5; W0[:,34:37]*=2.0
save_edit('W3',W3); save_edit('b3',b3); save_edit('W0',W0)
WA=current_weights()
def check(obs):
    o2=obs.copy(); o2[:,34:37]*=0.5
    out0=policy_forward(W,obs)[-1]; out1=policy_forward(WA,o2)[-1]
    return np.max(np.abs(out1[:,:3]-0.5*out0[:,:3])), np.max(np.abs(out1[:,3:]-out0[:,3:]))
print('target', check(tg_obs)); print('train', check(tr_obs))
raw_e=policy_forward(WA, np.concatenate([ (lambda o: (o.__setitem__((slice(None),slice(34,37)), o[:,34:37]*0.5), o)[1])(G['obs'][k,:len(P[k])].copy()) for k in range(16)]))[-1]
real_e=np.clip(0.3*np.clip(raw_e[:,:3],-1,1),-0.15,0.15)
ang,ok=twist_angle(real_e,intended); print('edited: executed vs intended angle >10deg frac', np.mean(ang[ok]>10), ' max ratio dev', np.nanmax(np.abs(real_e-0.5*intended)))
print(edited())
```