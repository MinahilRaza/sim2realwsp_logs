HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy under-reaches laterally, so far-side cubes are met with a finger on or beside them and the heavy cube then jams or stalls the grasp; marginal grasps drop the heavy cube sooner and more often, and a dropped cube that has tipped over leaves the policy frozen with the gripper closed above it; held cubes also sag because the hold actions are sized for the light cube.

The table of failed episodes shows one common end state in both environments: in all 9 training failures and in target episode 15 the cube lies tilted or tipped (90 degrees in 7 of the 10, 36-43 degrees in 3) and in most the policy has frozen for 180-360 steps with the gripper fully closed about 4-5 cm from the cube and arm actions near zero. The orientation reading in those states is 8 standard deviations from anything normal. So recovery from a drop is the step that fails, and the heavy cube makes drops and tipping more frequent. I will now test whether the freeze is caused by the tilt components of the orientation reading: on the frozen states, scale the quaternion x and y readings down by several factors (the cube itself is nearly symmetric, so a tipped cube is physically graspable like an upright one) and see whether the policy opens the gripper and moves towards the cube; and on normal hold, grasp and jam states measure how much the same change alters the actions. If the frozen states switch to re-approach behaviour while normal states barely change, reducing the first-layer reading of tilt is a strong candidate edit.

```python
def scale_tilt_reading(S, s):
    V = S.copy(); V[:, 3] *= s; V[:, 4] *= s
    return V

# frozen states: last 60 steps of failed episodes where gripper closed and arm still
frozen = []
for nm, O, A, fl in [('train', To, Ta, fails_T), ('target', Go, Ga, fails_G)]:
    for e in fl:
        seg = O[e, 440:500]
        m = (tilt_deg(seg[:, 3:7]) > 30) & (np.abs(A[e, 440:500, :7]).mean(axis=1) < 0.15)
        if m.sum() > 10:
            frozen.append((nm, e, seg[m]))
print('frozen-state groups:', [(n, e, len(s)) for n, e, s in frozen])

def cart_velocity(Wd, S):
    a = np.clip(act_raw(Wd, S), -1, 1)
    v = np.array([jac(s[10:17]) @ (ss_gain * ai[:7]) for s, ai in zip(S[:20], a[:20])]) * 1000   # mm/step (x,y,z)
    return a.mean(axis=0), v.mean(axis=0)

print('\nfrozen states: mean gripper command and predicted gripper velocity (mm/step) as the tilt reading is scaled; g2c vector shown for direction')
for nm, e, S in frozen:
    print(f' {nm} ep {e}: tilt {tilt_deg(S[:,3:7]).mean():.0f} deg, quat xy ({S[:,3].mean():+.2f},{S[:,4].mean():+.2f}), g2c mm ({S[:,7].mean()*1000:+.0f},{S[:,8].mean()*1000:+.0f},{S[:,9].mean()*1000:+.0f}), opening {(S[:,56]-S[:,57]).mean()*1000:.1f} mm')
    for s in [1.0, 0.5, 0.25, 0.0]:
        am, v = cart_velocity(W, scale_tilt_reading(S, s))
        print(f'    tilt reading x{s:4.2f}: a7 {am[7]:+.2f} | velocity ({v[0]:+.2f},{v[1]:+.2f},{v[2]:+.2f}) | mean |arm a| {np.abs(am[:7]).mean():.3f}')

# side effects on normal states
print('\nside effects of scaling the tilt reading on normal recorded states (mean abs change of clipped actions; a7 sign flips)')
groups = {'approach': APP, 'pre-lift': PL, 'steady hold (train)': HT[:1500], 'steady hold (target)': SG, 'jam ep16': J16, 'jam ep18': J18, 'ep6 stall': S6}
for nm, S in groups.items():
    a0g = np.clip(act_raw(W, S), -1, 1)
    line = f' {nm:20s} tilt mean {tilt_deg(S[:,3:7]).mean():5.1f}:'
    for s in [0.5, 0.25, 0.0]:
        a1g = np.clip(act_raw(W, scale_tilt_reading(S, s)), -1, 1)
        line += f' | x{s}: d|arm| {np.abs(a1g[:, :7]-a0g[:, :7]).mean():.4f} d a1 mean {np.mean(a1g[:,1]-a0g[:,1]):+.4f} a7 flips {(np.sign(a1g[:,7]) != np.sign(a0g[:,7])).mean():.3f} a7>0 {(a1g[:,7]>0).mean():.2f}'
    print(line)
```