HYPOTHESIS: The target gripper is ~2.5-3x slower and lags each command reversal, while the policy's pre-shaping regulator and arm-timed lift assume fast fingers. The gripper lags its set point at the moment of the lift, though the size of the lag differs between episodes and the contact gap varies with carton rotation (0.044-0.066 m).

Run 31 shows the policy's drive to close (with the gap clamped open) ramps up over the ~17 steps before contact and jumps at the bottom. During that ramp the regulator chatters to hold a pre-shape gap. At release the close drive ramps down at ~0.4 per step through zero, so a constant bias big enough to move the open command ~10 steps earlier would also open the gripper during carry. In seed 10 the gap trajectories look similar in both environments (0.063 at step ~58-61), yet training made contact at step 63 at a gap of ~0.066 (diagonal contact) and the target never did. That contradicts a pure "fingers too wide" story for this episode. I'll compare seed 10 step by step in both environments over steps 54-76: carton offset in the gripper frame, gap, command, contact flag and hand height. Finding whether the target hand was positioned differently, or the fingers were too wide, will tell me whether arm positioning (driven by the different gripper state) also differs.

```python
def stepcmp(s,t0,t1):
    i=seeds.index(s)
    print(f'seed {s}: t | TRN a7 gap m2e(xyz) grasp eefz | TGT a7 gap m2e(xyz) grasp eefz')
    for t in range(t0,t1):
        r=tr['obs'][s]; g=obs_t[i]
        print(t, f"| {tr['actions'][s,t,7]:+.1f} {r[t,60]-r[t,61]:.3f}", np.round(r[t+1,0:3],3), int(tr['phases'][s,t,1]), f"{r[t,51]:.3f}", f"| {act_t[i,t,7]:+.1f} {g[t,60]-g[t,61]:.3f}", np.round(g[t+1,0:3],3), int(tg['phases'][i,t,1]), f"{g[t,51]:.3f}")
stepcmp(10,54,76)
```