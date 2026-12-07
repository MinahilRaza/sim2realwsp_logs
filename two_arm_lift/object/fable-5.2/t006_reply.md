HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m, handles 2.8 cm higher and 1.4 cm farther out, rim 2.8 cm higher), and the policy follows a largely absolute approach path that now lands the open gripper on the taller, wider rim, where it keeps pushing down at saturated command without moving; in addition the hold height is absolute, so the lifted pot's bottom ends 2.8 cm lower relative to the 10 cm success line.

The stall is physical, not a decision to stop: in target failures the arms command a steady downward step (shoulder action saturated at +1, intended eef offset about -2 cm vertically per step) while the realised motion is zero, whereas the same commands in training produce -2.5 mm per step of descent. So the grippers rest on something about 2 cm above handle height and 5 cm inside the handle bar, which matches the rim of the larger pot (rim top at z = 0.968, wall outer face at 0.084 from centre). The successes also show a second, smaller issue: final pot-bottom heights are only 10-15 cm (seed 11 ends at 9.7 cm and fails), because the eef hold height is the same as in training while the pot bottom is 2.8 cm farther below the handles. Next I will verify the contact geometry using the eef orientation (finger axis and approach axis from the eef quaternion, finger positions in the pot frame at the stall), check which initial pot poses succeed or fail in the target, and compare when the grippers come down relative to how far out they are. If the inner finger sits over the wall top in failures and clears it in successes, the collision explanation is confirmed.

```python
def eef_R(obs, r):
    return quat_to_mat(obs[..., F[f'robot{r}_eef_quat']])

def yaw_of(obs):
    R = quat_to_mat(obs[..., F['pot_quat']])
    return np.degrees(np.arctan2(R[..., 1, 0], R[..., 0, 0]))

# orientation sanity check on training data at grasp time (t=40): axes of eef frame in world
for r in (0, 1):
    R = eef_R(obs_tr[:, 40], r)
    print(f'robot{r} eef axes in world at t=40 (train mean): x', R[:, :, 0].mean(0), ' y', R[:, :, 1].mean(0), ' z', R[:, :, 2].mean(0))
    print('   gripper qpos mean at t=10 / t=45 / t=300:', obs_tr[:, 10, F[f'robot{r}_gripper_qpos']].mean(0), obs_tr[:, 45, F[f'robot{r}_gripper_qpos']].mean(0), obs_tr[:, 300, F[f'robot{r}_gripper_qpos']].mean(0))

def finger_local(obs, r):
    """finger pad centres and approach axis in pot frame; assumes fingers slide along eef y axis"""
    Rp = quat_to_mat(obs[..., F['pot_quat']]); Re = eef_R(obs, r)
    e = obs[..., F[f'robot{r}_eef_pos']] - obs[..., F['pot_pos']]
    q = obs[..., F[f'robot{r}_gripper_qpos']]
    ya = Re[..., :, 1]; za = Re[..., :, 2]
    f1 = e + q[..., 0:1] * ya; f2 = e + q[..., 1:2] * ya
    tl = lambda v: np.einsum('...ji,...j->...i', Rp, v)
    return tl(e), tl(f1), tl(f2), tl(ya), tl(za)

print('\nTARGET, state at t=40 in pot frame (robot0 side: wall outer y=+0.084, rim top z=+0.084, bar centre y=0.174 z=0.074)')
print('seed succ yaw0  potxy            | r0: eef_local              finger1_y finger2_y  finger-axis(local)        approach-axis(local)')
yaw0 = yaw_of(obs_tg[:, 0])
for i in range(20):
    e, f1, f2, ya, za = finger_local(obs_tg[i, 40], 0)
    e1, g1, g2, yb, zb = finger_local(obs_tg[i, 40], 1)
    print(f'{seeds_tg[i]:3d} {int(succ_tg[i])} {yaw0[i]:7.1f} {obs_tg[i,0,:2]} | r0 {e} f_y {f1[1]:.3f} {f2[1]:.3f} f_x {f1[0]:.3f} {f2[0]:.3f} yax {ya} zax {za} | r1 {e1} f_y {g1[1]:.3f} {g2[1]:.3f} f_x {g1[0]:.3f} {g2[0]:.3f}')

print('\nTRAIN matched, t=20 (during descent) and t=40')
yaw0tr = yaw_of(obs_tr[:, 0])
for j in idx[:8]:
    for t in (20, 40):
        e, f1, f2, ya, za = finger_local(obs_tr[j, t], 0)
        e1, g1, g2, yb, zb = finger_local(obs_tr[j, t], 1)
        print(f'{j:3d} t={t} yaw {yaw0tr[j]:6.1f} | r0 {e} f_y {f1[1]:.3f} {f2[1]:.3f} f_x {f1[0]:.3f} {f2[0]:.3f} yax {ya} | r1 {e1} f_y {g1[1]:.3f} {g2[1]:.3f} f_x {g1[0]:.3f} {g2[0]:.3f}')
```