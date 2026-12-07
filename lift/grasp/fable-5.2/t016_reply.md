HYPOTHESIS: the cube is roughly three times heavier in the target environment (steady-hold load on joint 1 is 0.072 action units against 0.022 in training, ratio 3.3; joint 3 ratio 2.3); the policy's soft hold feedback lets this extra static load pull the held posture down, and its typical grasp, which ends 1-2 cm off-centre in x, lets the heavy cube pivot and slip out where the light cube stayed put.

The last run gave precise loads with small spread across episodes (extra load +0.050 on joint 1, -0.026 on joint 3, -0.024 on joint 5; standard deviations about 0.004-0.007 over 14 target holds), and the equilibrium model reproduces the observation: with the target load the predicted vertical speed at recorded target held states is about -0.005 mm per step (observed sink about -0.008), while with the training load the same states would rise at +0.09 mm per step, an equilibrium roughly 3 mm higher. So cancelling the extra load at the outputs of joints 1, 3 and 5 restores the training hold behaviour. That addresses sag and the episode 6 stall, but not the drops in episodes 0, 8, 15, which come from off-centre grasps. I will now trace how the off-centre grasp arises: step-by-step gripper and cube x and z, finger opening and the arm actions from first contact to lift in episodes 0 and 8 (target and training). If the offset appears because the arm starts moving up and outward before the fingers have finished closing, then the lift onset timing or the direction of the lift is a second place where the policy's computation can be adapted to the heavy cube.

```python
def grasp_trace(O, A, e, s0, s1, tag):
    print(f'--- {tag} ep {e}')
    print(' step | eef x    z     | cube x   z      | g2c x   y      z     | opening | u    | a1    a3    a5    a7   | tilt')
    u = integ_u(A[e:e+1, :, 7])[0]
    for s in range(s0, s1):
        o = O[e, s]
        print(f' {s:4d} | {o[45]:+.4f} {o[47]:.4f} | {o[0]:+.4f} {o[2]:.4f} | {o[7]:+.4f} {o[8]:+.4f} {o[9]:+.4f} | {o[56]-o[57]:.4f} | {u[s]:+.1f} | {A[e,s,1]:+.2f} {A[e,s,3]:+.2f} {A[e,s,5]:+.2f} {A[e,s,7]:+.2f} | {tilt_deg(o[3:7]):4.1f}')

grasp_trace(Go, Ga, 0, 84, 112, 'TARGET')
grasp_trace(To, Ta, 0, 84, 112, 'TRAIN ')
```