HYPOTHESIS: unknown — the divergence is tiny and starts at steps 2–5 in joint_acc/gripper_qvel/handle_qpos before any contact, pointing to changed passive dynamics (e.g. handle spring/damping, gravity on the handle, joint damping) rather than geometry.

Trajectories diverge almost immediately by ~1e-4 in accelerations and in handle_qpos while the arm is still 25 cm from the handle, so the environment's dynamics parameters differ (handle joint returns differently, or the controller/joint dynamics are slightly different); the geometry is unchanged (door/handle positions identical). The small differences then amplify through the deterministic policy. Now I'll examine what actually goes wrong in the failing target episodes 1, 5, 14 and the late one (9): max/final hinge angle, handle angle over time, whether the grasp slips (eef–handle distance jump), and the gripper actions, compared to training twins. I'll also check the free-handle dynamics (handle_qpos in the first 30 steps before contact) to identify the parameter change.

```python
for e in [1, 5, 14, 9, 0, 7]:
    for lab, o, a in [('tr', otr, atr), ('tg', otg, atg)]:
        h = fld(o[e], 'hinge_qpos')[:, 0]; hq = fld(o[e], 'handle_qpos')[:, 0]
        d = np.linalg.norm(fld(o[e], 'handle_to_eef_pos'), axis=-1)
        g = fld(o[e], 'gripper_qpos')[:, 0]
        t_turn = np.argmax(hq > 1.0) if (hq > 1.0).any() else -1
        t_open = np.argmax(h > 0.3) if (h > 0.3).any() else -1
        print(f'ep{e} {lab}: final hinge {h[-1]:.3f} max hinge {h.max():.3f} t_open {t_open} max handle {hq.max():.2f} t_turn {t_turn} '
              f'min d {d.min():.3f} d@200 {d[200]:.3f} d@499 {d[-1]:.3f} grip@100 {g[100]:.3f} grip@499 {g[-1]:.3f}')
print()
# free handle dynamics before contact: handle_qpos first 40 steps ep5
print('handle tr', fld(otr[5], 'handle_qpos')[:40, 0])
print('handle tg', fld(otg[5], 'handle_qpos')[:40, 0])
```