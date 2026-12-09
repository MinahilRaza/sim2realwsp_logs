HYPOTHESIS: The target's base velocity path (±0.15 per-component cap plus ~0.3-0.45 s extra lag) makes the base move at half the trained speed and respond late. The policy reads half-sized base velocities in its observation and its pushes overshoot the goal yaw. Body contact with the box is ruled out as a cause.

Base-to-box clearance is similar in both environments: during box motion the clearance is below 2 cm in only 1.8% of target and 0.1% of training samples, the exception being target 4, which succeeded anyway. So the robot does not shove the box with its body. "Box moving while near_box is false" is common in both environments (55% vs 47%), so the near_box metric (forearm midpoint within 0.12 m) simply misses many contacts; it is not a target anomaly. I will now record the findings in /work/notes.md. Then I will measure how strongly each observation group drives the actions, using finite-difference perturbations of the size of the input's spread on target observations. That tells me whether the policy relies on base_lin_vel/base_ang_vel, which are halved in the target, or mostly on box/goal geometry and last_action. If velocity inputs matter strongly, the halved velocity readings are an input pathway through which the cap changes the policy's decisions.

```python
notes = """# Notes: Spot push-box sim2real (spb_real_gap)
## Findings (diagnosis)
- Target: 3/16 success<60s; but 15/16 eventually succeed (61-420 s). Train same starts: 11/16.
- Target controller caps base velocity cmd at +-0.15 per component (terminal log 'limit [0.15,0.15,0.15]'); policy trained with +-0.3.
  Policy saturates: |act_vel|>0.15 in ~30-80% (vx), 70-97% (vy), 64-97% (wz) of target steps. Measured |v| target ~(0.09,0.13,0.135) vs train (0.148,0.257,0.260).
- Extra latency in target velocity path: cmd->measured best lag vx 12, vy 20-22, wz 7-9 steps (train 5,5-6,1-5). From wrapper smoothing (~5), SDK (~3, sends ~9 Hz), Spot walking (vy 15-17!). Gain ~0.93-1.0 when unclipped.
- Arm tracking same in both envs (lags 11-17 steps). Obs pipeline consistent (obs==logged, last_action==prev raw).
- Body level in target (proj grav x 0.004) vs nose-up 5deg in train (-0.09). Counterfactual: grav change moves actions by only ~0.01 -> not a network-level cause.
- ee_to_box z: train 0.161+-0.098, target 0.087+-0.025 (forearm lower on box).
- Box over-rotation in target: frac(e<-5deg) target 0.287 vs train 0.045; yaw-error sign changes 3.5 vs ~0-1. Long near-goal oscillations.
- Body-box contact not the cause (clearance<2cm during box motion: 1.8% tgt vs 0.1% train).
- Large raw outputs (|a|>>1) are normal in training too.
"""
open('/work/notes.md','w').write(notes)
# input-group sensitivity on target and training obs
X = Otg[::7].copy(); Xt = Otr[::7].copy()
base_tg = np.clip(act(X),-1,1); base_tr = np.clip(act(Xt),-1,1)
sd = Otr.std(0)
for nm,s in OBS_FIELDS.items():
    for lab,XX,bb in [('tg',X,base_tg),('tr',Xt,base_tr)]:
        Xm = XX.copy(); Xm[:,s] = Xm[:,s] + 0.5*sd[s]   # shift by half std
        d = np.clip(act(Xm),-1,1)-bb
        print(f'{nm:18s} {lab} +0.5sd  mean|d|', np.abs(d).mean(0).round(3))
```