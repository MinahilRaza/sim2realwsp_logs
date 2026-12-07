HYPOTHESIS: The 1.2x larger target pot raises the handle bar by 2.8 cm and moves it 1.4 cm outward relative to the pot centre. The policy's feedforward early descent reaches the bar too soon. In addition, its horizontal aim is partly anchored to the pot centre or absolute positions, so it aims about 1-1.5 cm inward of the real handle. Both put the fingers on the bar or rim.

Run 69 showed the size-gated upward drive delays the crossing to training-like times (steps 22-30). But the radial offset at that moment improves only from about -6 cm to -4 to -5 cm, not to training's -2 to -3 cm, so the predicted stuck rate barely improves (0.29/0.36 → 0.24/0.31).

That fits the recorded data: successful target grasps sit 1-1.5 cm more inward than training grasps (robot0 -1.4 vs -0.4 cm, robot1 2.5 vs 0.9 cm). The radial target itself seems biased inward by roughly the 1.4 cm outward handle shift.

Next I'll find which inputs set the radial aim, using target approach states (steps 10-60, before grasp). I'll shift these perceived quantities along each arm's radial direction:
- the pot centre,
- each handle position,
- gripper_to_handle,
- the arm itself (a consistent shift, for the feedback gain).

Converting each command change into an equilibrium shift tells me how much of the 1.4 cm handle displacement the policy actually follows. If the pot-centre pathway pulls the aim inward, the fix is a size-gated perception correction of that pathway.

```python
# radial unit vectors in world for each handle (from pot frame y axis)
def radial_dirs(obs):
    R = quat_to_mat(obs[...,3:7]); u = R[...,:,1]      # pot y axis in world
    return u, -u                                    # outward for handle0 is +pot_y, for handle1 -pot_y
mtg = np.zeros(tg['obs'].shape[:2],bool); mtg[:,10:60]=True
pre0 = np.cumsum(tg['phases'][...,2],1)==0; pre1 = np.cumsum(tg['phases'][...,3],1)==0
Ot = tg['obs'][mtg & pre0 & pre1]
u0,u1 = radial_dirs(Ot)
c_base = cmd_world(Ot, Wc)
def radial_cmd(c, r, u): return np.einsum('ni,ni->n', c[r], u)
def pert(O_, what, r, dist):
    o = O_.copy(); u = u0 if r==0 else u1
    if what=='pot': o[:,0:3] += dist*u
    if what=='h0': o[:,7:10] += dist*u0; o[:,13:16] += dist*u0
    if what=='h1': o[:,10:13] += dist*u1; o[:,16:19] += dist*u1
    if what=='hown': 
        if r==0: o[:,7:10] += dist*u0; o[:,13:16] += dist*u0
        else: o[:,10:13] += dist*u1; o[:,16:19] += dist*u1
    if what=='g_only':
        if r==0: o[:,13:16] += dist*u0
        else: o[:,16:19] += dist*u1
    if what=='habs_only':
        if r==0: o[:,7:10] += dist*u0
        else: o[:,10:13] += dist*u1
    if what=='potandh':   # whole pot (centre+both handles) moves along robot r's radial
        o[:,0:3] += dist*u; o[:,7:10] += dist*u; o[:,10:13] += dist*u; o[:,13:16] += dist*u; o[:,16:19] += dist*u
    return o
for r in (0,1):
    u = u0 if r==0 else u1
    base = radial_cmd(c_base, r, u)
    res_ = {}
    for what in ['hown','g_only','habs_only','pot','potandh']:
        c2 = cmd_world(pert(Ot, what, r, 0.014), Wc)
        res_[what] = np.mean(radial_cmd(c2, r, u)-base)
    print(f'robot{r} n={len(Ot)}: d radial cmd for +1.4cm outward shift of: ' + ', '.join(f'{k} {v:+.4f}' for k,v in res_.items()))
```