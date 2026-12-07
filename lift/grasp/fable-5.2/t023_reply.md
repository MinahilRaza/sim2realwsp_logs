HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy's lateral targeting is a compromise between following the cube (strong, fast response to g2c y) and a pull towards a preferred lateral arm position, so it arrives with g2c y of about 0.23 x cube y + 9 mm (up to 15-18 mm for cubes on the far side); the light cube is pushed into the hand by the fingers, the heavy cube is not, which produces the jams and stalls.

The last probe overturns the idea that the lateral response is weak: shifting the cube sideways by 10 mm changes a2 by +0.74 and a0 by +0.16 (about 4 mm per step of lateral speed), yet the recorded lateral actions during the approach stay near +0.06 and -0.05 for any g2c y between -10 and +30 mm. So the gripper sits at an equilibrium where the strong pull towards the cube is balanced by something else, and the lateral error at arrival is a calibration error of that balance rather than a slow correction. The arrival relation (0.23 x initial error + 5.6 mm) and the drift of held cubes towards negative y in training both fit a second term that pulls the arm towards a preferred lateral position. I will now separate the two terms with forward passes on approach states: the response to changing only g2c y, only cube y, and to moving the gripper sideways with the cube fixed (joints, gripper y and g2c y changed consistently through the kinematic model), and compute where the net lateral drive vanishes. If the pull towards the cube enters through the g2c y reading, then strengthening how the first layer reads g2c y would shrink the arrival error in proportion, which I can then verify by recomputing the equilibrium with edited weights.

```python
def lat_drive(Wd, S):
    a = np.clip(act_raw(Wd, S), -1, 1)[:, :7]
    return (a * ss_gain * Jy).sum(axis=1) * 1000, a     # predicted steady lateral gripper speed mm/step per state

def shift_eef_lateral(obs, dy):
    """move the gripper sideways by dy (m) with joints 0 and 2 (min norm), cube fixed; consistent joint pos/cos/sin, eef y, g2c."""
    out = obs.copy()
    for i in range(len(obs)):
        q = obs[i, 10:17]
        Jf = jac(q)
        A_ = Jf[1:2, [0, 2]]
        dq = np.linalg.pinv(A_) @ np.array([dy])
        qn = q.copy(); qn[[0, 2]] += dq
        dp = (fk(qn) - fk(q))[0]
        out[i, 10:17] = qn; out[i, 17:24] = np.cos(qn); out[i, 24:31] = np.sin(qn)
        out[i, 45:48] = obs[i, 45:48] + dp
        out[i, 7:10] = obs[i, 7:10] - dp
    return out

sub = SA[:250]
v0, a0_ = lat_drive(W, sub)
print('approach states (n=%d): mean predicted lateral speed %.3f mm/step; mean g2c y %.1f mm' % (len(sub), v0.mean(), sub[:, 8].mean() * 1000))
print('\nchange in mean lateral drive (mm/step) and in a0, a2, a4, a6 for separate perturbations of 5 mm:')
def rep(name, V):
    v, a = lat_drive(W, V)
    d = (a - a0_).mean(axis=0)
    print(f' {name:46s}: d(lateral speed) {v.mean()-v0.mean():+.3f} | d a0 {d[0]:+.4f} d a2 {d[2]:+.4f} d a4 {d[4]:+.4f} d a6 {d[6]:+.4f}')
V = sub.copy(); V[:, 8] += 0.005; rep('g2c y +5 mm only (obs 8)', V)
V = sub.copy(); V[:, 1] += 0.005; rep('cube y +5 mm only (obs 1)', V)
V = sub.copy(); V[:, 1] += 0.005; V[:, 8] += 0.005; rep('cube moved +5 mm (obs 1 and 8)', V)
V = sub.copy(); V[:, 46] -= 0.005; rep('eef y -5 mm only (obs 46)', V)
rep('gripper moved -5 mm, cube fixed (joints, eef, g2c)', shift_eef_lateral(sub, -0.005))
Vb = shift_eef_lateral(sub, -0.005); Vb[:, 7:10] = sub[:, 7:10]; Vb[:, 0:3] = sub[:, 0:3] + (Vb[:, 45:48] - sub[:, 45:48])
rep('gripper and cube both moved -5 mm (g2c same)', Vb)

# equilibrium lateral offset: move the gripper sideways until net lateral drive vanishes
print('\nlateral drive vs gripper displacement (cube fixed), approach states; equilibrium where it crosses zero:')
ds = [-0.012, -0.008, -0.004, 0.0, 0.004, 0.008, 0.012, 0.016]
vals = []
for d in ds:
    v, _ = lat_drive(W, shift_eef_lateral(sub, d))
    vals.append(v.mean())
    print(f'  gripper moved {d*1000:+5.1f} mm (g2c y becomes {(sub[:,8].mean()-d)*1000:+5.1f} mm): lateral drive {v.mean():+.3f} mm/step')
```