HYPOTHESIS: the cube is about three times heavier in the target environment; the failures are sloppy grasps that the light cube forgave – a finger landing on a cube that is 12–16 mm off in y or lying diagonally – which now stall, jam, slip out or tip the cube, after which the policy freezes on the out-of-range tilt reading.

The drop analysis rules out the grip-command idea. At every drop in both environments the integrated gripper command is saturated at fully closed (c = +1, a7 positive in 65–100% of the preceding steps). So the cube is not released; it slips out of weak corner pinches (target drops happen at openings of 48–55 mm, the diagonal of a 40 mm cube). Cube yaw near 45° is the common factor: six of the 20 target episodes have yaw above 35°, and five of them are the troubled ones (0, 8, 15, 16, 18). That leaves three places where an edit could help, and I will examine the sideways alignment first because it sits upstream of the stalls and jams. The y error converges at only about 0.1–0.2 mm per step while the gripper descends at 2.3 mm per step. I will measure by counterfactual forward passes how strongly the policy's arm actions respond to a sideways cube offset in approach states, which input carries it (gripper-to-cube y, cube y, or gripper y), and what the same perturbation does in hold states. If the response is weak, unsaturated, and carried by one reading, amplifying that reading is a candidate edit.

```python
STEADY = 8.8e-3   # rad per step per unit action at steady state (kp 50, kd 2*sqrt(50), 0.05 rad per unit action): 0.05*50/14.14*0.05 s  -- derived, used as a scale only
def eef_vel(O, a):
    J = jac_b(O[:, 10:17])[:, :3, :]
    return np.einsum('nij,nj->ni', J, a[:, :7]) * STEADY * 1000   # mm/step, steady-state equivalent

def perturb(O, what, dy):
    O = O.copy()
    if what in ('cube', 'both'): O[:, 1] += dy
    if what in ('g2c', 'both'): O[:, 8] += dy
    if what == 'eef': O[:, 46] -= dy
    if what == 'all3': O[:, 1] += dy; O[:, 8] += dy
    return O

# approach states: train, t in 30..75 (pre-contact), all episodes subsampled
app = To[:, 30:76:3].reshape(-1, 60)
app_late = To[:, 60:78:2].reshape(-1, 60)
hold = sample(mtr, To, 600)
a0 = policy_act(W, app)
print('approach states: mean |a| per action dim:', np.abs(a0).mean(0).round(2), ' frac saturated (|a|>0.99):', (np.abs(a0) > 0.99).mean(0).round(2))
print('recorded lateral speed in approach: mean eef vy (mm/step) %.3f ; from model %.3f' % (np.diff(To[:, 30:76, 46], axis=1).mean() * 1000, eef_vel(app, a0)[:, 1].mean()))
for nm, S_ in (('approach t=30-75', app), ('late approach t=60-77', app_late), ('hold', hold)):
    base = policy_act(W, S_); vb = eef_vel(S_, base)
    print(f'\n{nm}: n={len(S_)}  g2c y mean {S_[:,8].mean()*1000:+.1f} mm')
    for what in ('both', 'g2c', 'cube', 'eef'):
        for dy in (0.005, -0.005, 0.010):
            a = policy_act(W, perturb(S_, what, dy)); v = eef_vel(S_, a)
            da = (a - base).mean(0)
            print(f'   shift {what:5s} y by {dy*1000:+5.0f} mm: d(action) {np.round(da, 3)} | d(eef vel) mm/step x {(v-vb)[:,0].mean():+.3f} y {(v-vb)[:,1].mean():+.3f} z {(v-vb)[:,2].mean():+.3f}')
```