HYPOTHESIS: The target environment delays all actions by two control steps and halves the joint stiffness (0.71x speed); the policy's high-gain feedback on joint velocity and position, which in training produces smooth deceleration and only fine dither, becomes a relay limit cycle with the dead time (period about 9 steps, velocity swinging between -0.115 and +0.05 rad/s on joint 0), so the approach to the carton is late and poorly controlled when the gripper closes.

The joint-0 trace shows the mechanism directly: in training the command tapers smoothly from -1 to about -0.1 over ten steps and velocity settles, whereas in the target the command stays at -1, flips to +1 for two or three steps, and returns to -1, repeating with a period of about 9 steps because each correction only shows up in velocity two steps after it is issued. The command autocorrelation confirms it across joints: training has a strong alternation at lag 1-2 (dither), the target has slowly varying commands with periodicity near 10-13 steps. What I still do not know is how this turns into grasp failures, so I will look at the grasp approach itself: the carton position in the gripper frame, hand height, finger opening and gripper command around the first closing in matched episodes, and across all episodes the hand-to-carton offset at the moment the fingers first close in both environments. If the fingers close in the target while the hand is displaced from where training closes them, the gripper trigger and its timing relative to the arm are the key failure point; if the offsets match but the carton still falls, the arm oscillation during the hold is.

```python
M2E = OBS_FIELDS['milk_to_eef_pos']
def show_grasp(e, steps):
    print(f'\nEPISODE {e}: step | TRAIN milk_in_gripper_frame(x,y,z), eef_z, finger, a7, grasp | TARGET same')
    for t in steps:
        gt = int(tr['phases'][e, t, 1]); gg = int(tg['phases'][e, t, 1])
        print(f'{t:4d} | {np.round(obs_tr[e,t,M2E],3)} {obs_tr[e,t,EP][2]:.3f} {obs_tr[e,t,GQ][0]:.4f} {act_tr[e,t,7]:+.2f} {gt} | '
              f'{np.round(obs_tg[e,t,M2E],3)} {obs_tg[e,t,EP][2]:.3f} {obs_tg[e,t,GQ][0]:.4f} {act_tg[e,t,7]:+.2f} {gg}')
show_grasp(2, range(24, 70, 2))
show_grasp(16, range(30, 100, 3))

# for every episode: first step where finger opening drops below 0.030 after having been > 0.036 (first real closing),
# and the carton position in the gripper frame + tilt at that step
def first_close(obs):
    g = obs[:, GQ.start]
    opened = False
    for t in range(len(g)):
        if g[t] > 0.036: opened = True
        if opened and g[t] < 0.030: return t
    return -1
print('\nfirst closing (finger < 0.030 after opening): ep | TRAIN step, milk_in_gripper, milk moved(m) | TARGET step, milk_in_gripper, milk moved(m)')
rows = []
for e in range(20):
    r = []
    for d in (obs_tr, obs_tg):
        t = first_close(d[e])
        moved = np.linalg.norm(d[e, t, MP] - d[e, 5, MP]) if t >= 0 else np.nan
        r.append((t, np.round(d[e, min(t + 1, 499), M2E], 3) if t >= 0 else None, moved))
    rows.append(r)
    print(f'{e:2d} | {r[0][0]:4d} {r[0][1]} {r[0][2]:.3f} | {r[1][0]:4d} {r[1][1]} {r[1][2]:.3f}   target success {int(tg["success"][e])}')
```