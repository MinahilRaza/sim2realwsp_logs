HYPOTHESIS: The target environment makes the arm about 0.71x as fast (the joint controller behaves like the training one slowed in time by 0.71) and delays every action by two control steps; the policy's gripper decisions depend on the joint speed it reads, so the slower arm produces premature closing and sustained finger oscillation during the approach, which causes most failed grasps.

The release check is reassuring and adds a strong confirmation of the diagnosis: at the moment the policy first commands "open" after the lift, the median joint velocities in the target are (0.12, -0.04, 0.11, -0.09, -0.10, -0.10, 0.11) rad/s, and divided by 0.71 they equal the training values (0.16, -0.06, 0.15, -0.13, -0.14, -0.14, 0.16) joint by joint, so the target arm runs the same motion at 0.71 of the speed. Under the corrected reading the release command comes about one step later than recorded (carton about 7 mm further along), so placing is not endangered. One target failure, episode 13, lifts the carton but releases it at x = 0.20, outside the compartment, and I do not yet understand it; episodes 1, 9 and 10 grasp without lifting. I will look at episode 13 in both environments (hand and carton path, carton tilt, gripper state) and at the grasp quality in episodes 1, 9, 10 (hand offset from the carton when the fingers close, compared with training) to see whether these are also consequences of the finger oscillation or a separate problem that the speed reading would not address.

```python
def show_ep(e, steps, envs=('train', 'target')):
    print(f'\nEPISODE {e}: step | TRAIN eef, milk, tilt, finger, a7, [arm actions], phases | TARGET same')
    for t in steps:
        s = f'{t:4d} |'
        for d, o, a in ((tr, obs_tr, act_tr), (tg, obs_tg, act_tg)):
            ph = ''.join('X' if p else '.' for p in d['phases'][e, t])
            s += f' {np.round(o[e,t,EP],2)} {np.round(o[e,t,MP],2)} {tilt_deg(o[e,t,MQ]):3.0f} {o[e,t,60]:.3f} {a[e,t,7]:+.1f} {ph} |'
        print(s)
show_ep(13, list(range(80, 250, 6)))
# grasp geometry at first grasp onset: carton in gripper frame, carton tilt, in train vs target
print('\nfirst grasp onset geometry: ep | TRAIN step, carton in gripper frame, tilt | TARGET step, carton in gripper frame, tilt, finger | target outcome (phases reached)')
for e in range(20):
    s = f'{e:2d} |'
    for d, o in ((tr, obs_tr), (tg, obs_tg)):
        g = d['phase_first_step'][e, 1]
        if g < 0: s += '   no grasp                          |'; continue
        s += f' {g:3d} {np.round(o[e, min(g + 2, 499), M2E], 3)} tilt {tilt_deg(o[e, g, MQ]):3.0f} f {o[e, g, 60]:.3f} |'
    s += ' ' + ''.join('X' if p >= 0 else '.' for p in tg['phase_first_step'][e])
    print(s)
```