HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy arrives at the cube with a lateral error it corrects far too slowly (g2c y at arrival = 0.23 x initial error + 5.6 mm, up to 15-18 mm), so in about a fifth of initial states a finger lands on or beside the cube; the light cube is pushed into place (training success 0.91 in that group) but the heavy cube jams, tilts or sits off-centre and the lift is withheld (target success 0.50 in that group, 3 of 4 episodes in serious trouble).

The last table makes the dependence on arrival alignment explicit: the four target episodes with arrival |g2c y| of 12 mm or more spent only 24% of the episode lifted and two of them failed, while the 16 target episodes with smaller errors behaved like training apart from the pinch-drop in episode 15. In the same four initial states training succeeded every time, with delays in two. Because 22 of 100 training initial states fall in this group, this mechanism alone predicts a target failure rate of roughly 10-15%, matching what was observed. So the most valuable repair is to make the lateral alignment faster during the approach, which is a "how strongly it acts" change. I will now map the lateral pathway with counterfactual forward passes on approach states: shift the cube sideways by several amounts (consistently in cube y and g2c y) and record the response of every joint action and the lateral gripper velocity this produces through the kinematic Jacobian, to find which outputs carry the lateral correction, where it saturates, and how much headroom there is.

```python
# approach states: training data, steps 15-72, gripper still above the cube, fingers open
def approach_sample(O, n, seed, lo=15, hi=72):
    m = np.zeros(O.shape[:2], dtype=bool); m[:, lo:hi] = True
    m &= (O[..., 9] < -0.04)
    ii = np.argwhere(m)
    r = np.random.RandomState(seed).choice(len(ii), size=min(n, len(ii)), replace=False)
    return O[ii[r, 0], ii[r, 1]], ii[r]

SA, SAidx = approach_sample(To, 800, 3)
print('approach sample: n', len(SA), 'mean g2c', SA[:, 7:10].mean(axis=0), 'std', SA[:, 7:10].std(axis=0))

def shift_cube(S, dx=0.0, dy=0.0, dz=0.0):
    V = S.copy()
    V[:, 0] += dx; V[:, 7] += dx
    V[:, 1] += dy; V[:, 8] += dy
    V[:, 2] += dz; V[:, 9] += dz
    return V

# Jacobian for lateral velocity at approach configurations
Jy = np.mean([jac(s[10:17])[1] for s in SA[:60]], axis=0)
Jx = np.mean([jac(s[10:17])[0] for s in SA[:60]], axis=0)
Jz = np.mean([jac(s[10:17])[2] for s in SA[:60]], axis=0)
print('mean Jacobian rows at approach configs: dy/dq', np.round(Jy, 3), '\n dx/dq', np.round(Jx, 3), '\n dz/dq', np.round(Jz, 3))
ss_gain = alpha / (1 - np.array([res[j][0][1] for j in range(7)]) / 0.05)   # steady-state rad/step per action unit
print('steady-state joint rate per action unit (rad/step):', np.round(ss_gain, 4))

base = np.clip(act_raw(W, SA), -1, 1)
print('\nresponse of mean action to a sideways cube shift (cube y and g2c y), approach states:')
print(' shift mm | d a0     d a1     d a2     d a3     d a4     d a5     d a6     d a7   | implied lateral speed change mm/step (steady state)')
for dy in [-0.03, -0.02, -0.01, -0.006, -0.003, 0.003, 0.006, 0.01, 0.02, 0.03]:
    a = np.clip(act_raw(W, shift_cube(SA, dy=dy)), -1, 1)
    d = (a - base).mean(axis=0)
    vy = (Jy * ss_gain * d[:7]).sum() * 1000
    print(f' {dy*1000:+6.1f} | ' + ' '.join(f'{v:+.4f}' for v in d) + f' | {vy:+.4f}')

# same but binned by the actual current gy of the state: local slope of response
print('\nmean lateral actions vs signed g2c y in recorded approach states (train, steps 15-72):')
m = np.zeros(To.shape[:2], dtype=bool); m[:, 15:72] = True; m &= (To[..., 9] < -0.04)
gy = To[..., 8]
vyrec = np.zeros_like(gy); vyrec[:, :-1] = To[:, 1:, 46] - To[:, :-1, 46]
for lo, hi in [(-45, -20), (-20, -10), (-10, -5), (-5, 0), (0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 50)]:
    mm = m & (gy * 1000 >= lo) & (gy * 1000 < hi)
    if mm.sum() < 20: continue
    a = Ta[mm]
    print(f' gy in [{lo:+4d},{hi:+4d}) mm n={mm.sum():5d}: a0 {a[:,0].mean():+.4f} a2 {a[:,2].mean():+.4f} a4 {a[:,4].mean():+.4f} a6 {a[:,6].mean():+.4f} | recorded eef vy {vyrec[mm].mean()*1000:+.4f} mm/step (d gy/step = {-vyrec[mm].mean()*1000:+.4f})')
```