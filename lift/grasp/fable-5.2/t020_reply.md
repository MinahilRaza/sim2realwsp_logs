HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy's lazy lateral alignment (about 0.07 action units for any lateral error above 6 mm), its x overshoot before the fingers close and its soft hold are all forgiven by a light cube but lead to jams, pivot-out drops and sag with the heavy one.

The last run shows the lateral correction during the approach is not rate limited but simply weak: joints 0 and 2 are never saturated and their mean command saturates near 0.07 (with opposite signs on the two joints) for any error above 6 mm, giving only about 0.12 mm per step of lateral closing while the descent runs at full speed; the lateral error at arrival is 0.23 times the initial error plus a constant 5.6 mm. In x, the lift-off offset follows the cube's x position (correlation 0.75) and the arrival offset (0.74). These are properties of the approach that would be risky to re-tune without a simulator, so I will first evaluate the edit I can justify quantitatively, which is cancelling the extra payload load, and check what it would do in the stall of episode 6. I will probe the recorded stall states: the predicted net vertical motion with the target load and with the load cancelled, as a function of a rigid upward displacement, to find the new equilibrium height; and I will test which observation features hold the lift back there (lateral offset in the grip, low position of the cube in the fingers, finger asymmetry) by replacing them one at a time with typical hold values. If cancelling the load moves the predicted equilibrium above 0.84 m with margin, the payload edit alone fixes that failure class; otherwise the stall needs a stronger lift response.

```python
# ep 6 target stall states
S6 = Go[6, 150:499:3].copy()
print('ep 6 stall: n states', len(S6), 'mean cube z %.4f eef z %.4f' % (S6[:, 2].mean(), S6[:, 47].mean()))
print('predicted mean gripper velocity (mm/step) vs rigid upward shift; target load vs load cancelled (= training load)')
print('  dz mm | target load: vx vz | load cancelled: vx vz | mean a1 a3 a5')
for dz in [0.0, 0.003, 0.006, 0.010, 0.015, 0.020, 0.030]:
    S = shift_xz(S6, 0.0, dz)
    vxg, vzg, a = net_velocity(W, S, L_target)
    vxt, vzt, _ = net_velocity(W, S, L_train)
    print(f'  {dz*1000:+6.1f} | {vxg:+.4f} {vzg:+.4f} | {vxt:+.4f} {vzt:+.4f} | {a[1]:+.4f} {a[3]:+.4f} {a[5]:+.4f}')

# which features hold the lift back? replace one feature group at a time by typical target-hold values
typ = SG.mean(axis=0)
def variant(S, name):
    V = S.copy()
    if name == 'gy->0 (cube y moved)':
        V[:, 1] -= V[:, 8]; V[:, 8] = 0.0
    elif name == 'gz->typ (cube z moved)':
        d = typ[9] - V[:, 9]; V[:, 2] += d; V[:, 9] += d
    elif name == 'gx->typ (cube x moved)':
        d = typ[7] - V[:, 7]; V[:, 0] += d; V[:, 7] += d
    elif name == 'fingers symmetric (same opening)':
        op = V[:, 56] - V[:, 57]; V[:, 56] = op / 2; V[:, 57] = -op / 2
    elif name == 'fingers typ':
        V[:, 56:58] = typ[56:58]
    elif name == 'cube quat typ yaw kept, tilt removed':
        q = V[:, 3:7].copy(); q[:, 0] = 0; q[:, 1] = 0; q /= np.linalg.norm(q, axis=1, keepdims=True); V[:, 3:7] = q
    elif name == 'joint vel/acc -> 0':
        V[:, 31:45] = 0.0
    elif name == 'gripper qvel -> 0':
        V[:, 58:60] = 0.0
    return V

base = np.clip(act_raw(W, S6), -1, 1).mean(axis=0)
print('\nep 6 stall, mean action at recorded states: a1 %+.4f a3 %+.4f a5 %+.4f a7 %+.3f' % (base[1], base[3], base[5], base[7]))
for name in ['gy->0 (cube y moved)', 'gz->typ (cube z moved)', 'gx->typ (cube x moved)', 'fingers symmetric (same opening)', 'fingers typ', 'cube quat typ yaw kept, tilt removed', 'joint vel/acc -> 0', 'gripper qvel -> 0']:
    a = np.clip(act_raw(W, variant(S6, name)), -1, 1).mean(axis=0)
    print(f'  {name:38s}: a1 {a[1]:+.4f} a3 {a[3]:+.4f} a5 {a[5]:+.4f} a7 {a[7]:+.3f}  (change a1 {a[1]-base[1]:+.4f})')
print('\ntypical target hold: g2c', typ[7:10], 'fingers', typ[56:58], '| ep 6 stall: g2c', S6[:, 7:10].mean(axis=0), 'fingers', S6[:, 56:58].mean(axis=0))
print('NORM: clip_obs', NORM['clip_obs'], 'epsilon', NORM['epsilon'])
sd = np.sqrt(NORM['obs_var'] + NORM['epsilon'])
for n_, sl in OBS_FIELDS.items():
    print(f'  {n_:22s} mean {np.round(NORM["obs_mean"][sl], 4)} std {np.round(sd[sl], 4)}')
```