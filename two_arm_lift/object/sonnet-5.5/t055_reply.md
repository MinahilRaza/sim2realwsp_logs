HYPOTHESIS: The 1.2x larger target pot raises the handle bar and rim by 2.8 cm and moves the bar 1.4 cm outward. The policy's approach is a velocity-driven feedforward motion that descends to the trained absolute height (about 0.93 m, guided horizontally by gripper_to_handle but not vertically), so in the target the fingers hit the higher bar or rim before the gripper is over the bar.

Run 54 showed which inputs dominate the policy's approach commands:
- Its own joint velocities and accelerations dominate, including cross-arm coupling.
- gripper_to_handle comes next.
- Joint positions, eef position and handle position matter much less.

This explains why the perceived-height shift did nothing. Descent depth is set by the motion's own dynamics, not by where the arm or handle is.

Before choosing between an anticipation edit (less descent when the pot is larger) and an outward-earlier edit, I want to check which initial conditions let target arms avoid landing. For each target arm and its seed-matched training arm, I'll relate getting stuck to pot yaw, pot xy, and the arm's initial radial and lateral offsets.

If landing-free target arms are those starting more outward radially, an "approach from farther out" fix is supported. If they are those with more vertical clearance, the fix should reduce or delay the descent.

```python
rows=[]
for e,s in enumerate(tg['seed']):
    o = tg['obs'][e,0]; R = quat_to_mat(o[3:7])
    yaw = np.degrees(np.arctan2(R[1,0],R[0,0]))
    d0,d1 = handle_frame_path(tg['obs'][e,:1])
    for r,d in ((0,d0),(1,d1)):
        st = A_tg[A_tg.r==r].iloc[e]
        rows.append(dict(seed=int(s), r=r, yaw=yaw, potx=o[0], poty=o[1], y0=d[0,1], x0=d[0,0], z0=d[0,2],
                         stuck=bool(st.stuck), grasp_ever=st.gfirst>=0, gfrac=st.gfrac, succ=int(tg['success'][e])))
S = pd.DataFrame(rows)
print(S.round(3).to_string())
print(S.groupby('stuck')[['yaw','y0','x0','z0']].mean().round(3))
print('corr stuck vs |yaw|', np.corrcoef(S.stuck, np.abs(S.yaw))[0,1].round(2), 'vs y0', np.corrcoef(S.stuck, S.y0)[0,1].round(2), 'vs x0', np.corrcoef(S.stuck,S.x0)[0,1].round(2))
```