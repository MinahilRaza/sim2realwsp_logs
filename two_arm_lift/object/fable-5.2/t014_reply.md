HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy descends feed-forward along a path timed in absolute robot coordinates, so its open fingers reach the height of the rim and handle bars about 15 steps too early, before the horizontal alignment is finished, land on top of the rim or a bar and stay pressed there; the absolute hold height also leaves too little lift clearance.

The quaternion relation is settled (the site quaternion is the eef orientation times a fixed -90° turn about z, with w ≥ 0), so observations can be rebuilt from joint angles. Looking again at the stall positions, not every failure rests on the rim: in seed 8 both fingers are outside the wall and one sits exactly over a handle side bar, whose top is at the same height as the rim. So the common factor is touching down on top of something solid instead of straddling a bar. To make this measurable I will define, from recorded data, a touchdown test: the height of each fingertip in the pot frame and whether its footprint lies over the body, a side bar or the main bar when it reaches bar-top height. I will calibrate the fingertip offset from the stalled target episodes (the resting finger should sit at the bar/rim top, local z 0.084) and then check that the same test separates recorded training approaches (should mostly pass through) from recorded target failures (should land on top). If it does, it is the right yardstick for comparing edits.

```python
def tips_local(obs, r, tip=0.0):
    """finger pad points (2 fingers) in pot frame, optional offset along approach axis; also eef local"""
    Rp = quat_to_mat(obs[..., F['pot_quat']]); Re = eef_R(obs, r)
    e = obs[..., F[f'robot{r}_eef_pos']] - obs[..., F['pot_pos']]
    g = obs[..., F[f'robot{r}_gripper_qpos']]
    ya = Re[..., :, 1]; za = Re[..., :, 2]
    pts = np.stack([e + g[..., 0:1] * ya + tip * za, e + g[..., 1:2] * ya + tip * za], -2)     # [...,2,3]
    loc = np.einsum('...ji,...kj->...ki', Rp, pts)
    if r == 1: loc = loc * np.array([-1, -1, 1])     # mirror so that own handle is at +y for both robots (180 deg turn about z)
    eloc = np.einsum('...ji,...j->...i', Rp, e)
    if r == 1: eloc = eloc * np.array([-1, -1, 1])
    return loc, eloc

# calibrate tip offset from stalled target failures (t=40..100): height of the lower finger pad centre above the bar/rim top (0.084)
print('stalled target failures: lower finger pad centre height above rim/bar top (local z - 0.084), median over t=40..100; and its (x,y)')
for i in fail_i:
    for r in (0, 1):
        loc, eloc = tips_local(obs_tg[i, 40:101], r)
        low = loc[np.arange(61), loc[:, :, 2].argmin(1)]
        moved = np.abs(obs_tg[i, 100, F[f'robot{r}_eef_pos']] - obs_tg[i, 40, F[f'robot{r}_eef_pos']]).max()
        print(f' seed {seeds_tg[i]:2d} r{r}: lower pad z-0.084 = {np.median(low[:, 2]) - 0.084:+.4f}  xy=({np.median(low[:, 0]):+.3f},{np.median(low[:, 1]):+.3f})  other pad xy=({np.median(loc[:, :, 0].sum(1) - low[:, 0]):+.3f},{np.median(loc[:, :, 1].sum(1) - low[:, 1]):+.3f}) z-0.084={np.median(loc[:, :, 2].sum(1) - low[:, 2]) - 0.084:+.4f}  eef moved {moved*1000:.1f} mm  grasp-phase share {ph_tg[i, 40:101, 2 + r].mean():.2f}')
```