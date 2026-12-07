HYPOTHESIS: The policy never saw the handle height vary in training: the pot was always the same size and resting on the table. It has therefore learned to descend to a fixed absolute height and ignores the observed handle height. In the target the larger pot puts the bar 2.8 cm higher, so the arm descends onto it and gets stuck before it has moved outward.

Run 46 showed the policy's early-approach command is closed-loop in x and in the outward direction: a 2 cm handle shift in x gives about 0.55-0.64 cm of commanded motion per step. In z it is almost open-loop: a 2.8 cm higher handle changes the commanded z by only about 0.03 mm per step. So the policy cannot "see" that the handle is higher.

To give it that ability through its own computation, I need to know which inputs carry its height regulation. The options are:
- the eef_pos z input,
- the joint angles (q, cos q, sin q),
- the gripper_to_handle z input.

Next I'll apply counterfactual perturbations to early training observations: (a) the whole arm consistently 2.8 cm higher (joint angles via the fitted Jacobian pseudo-inverse, plus eef and gripper_to_handle updated); (b) only eef z; (c) only joints; (d) only gripper_to_handle z. If (b) carries most of (a)'s response, a perception shift on the eef z input is a clean fix. If (c) dominates, I need to shift the joint-angle pathways.

```python
NM = NORM
mu = np.asarray(NM['obs_mean']) if 'obs_mean' in NM else None
print(list(NM.keys()) if hasattr(NM,'keys') else type(NM))
def arm_slices(r):
    b = 50*r
    return dict(q=slice(19+b,26+b), c=slice(26+b,33+b), s=slice(33+b,40+b), eef=slice(54+b,57+b),
                g=slice(13,16) if r==0 else slice(16,19))
def perturb(obs, r, J, dz, parts):
    o = obs.copy(); S = arm_slices(r)
    dp = np.array([0,0,dz])
    dq = np.linalg.pinv(J.T) @ dp     # dp = dq @ J  -> dq = dp @ pinv(J)
    dq = dp @ np.linalg.pinv(J)
    if 'q' in parts:
        q = o[..., S['q']] + dq
        o[..., S['q']] = q; o[..., S['c']] = np.cos(q); o[..., S['s']] = np.sin(q)
    if 'eef' in parts: o[..., S['eef']] += dp
    if 'g' in parts: o[..., S['g']] -= dp
    return o, dq
for r,J in [(0,J0),(1,J1)]:
    base = cmd_vel(O,W,r,J)
    for parts in [('q','eef','g'),('eef',),('q',),('g',),('q','eef')]:
        o2,dq = perturb(O,r,J,0.028,parts)
        dv = cmd_vel(o2,W,r,J)-base
        print(f'robot{r} arm +2.8cm via {parts}: d cmd step {dv.mean(0).round(4)}')
    print('   dq used', dq.round(3), 'check dp', (dq@J).round(4))
```