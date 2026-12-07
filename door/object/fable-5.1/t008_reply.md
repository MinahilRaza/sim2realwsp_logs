HYPOTHESIS: the door/handle dynamics differ in the target (contact at ~0.12 m from the handle already produces different handle/hinge motion), with the most likely change being in the handle joint (spring/damping/friction) causing the handle to behave differently under the gripper's push.

The table shows a surprising thing: in episodes 0, 8, 17, 19 the first divergence occurs at steps 17-21 when the grip site is still ~0.12 m from the handle, and in training the handle_qpos goes negative (-0.005 to -0.015) while in the target it stays ~-0.001. Something touches the door early (perhaps the fingers or the arm hitting the door leaf/handle from above), and the handle and hinge respond differently. In the remaining episodes divergence happens at closer range (0.03-0.05 m) and the target handle turns less (negative dhq) in the first 10 steps after contact. I will inspect the early steps of ep0 and ep17 (both envs) to see what moves, including the door_pos and hinge, to decide whether it's the handle joint or the hinge that behaves differently.

```python
for e in [0,17]:
    print(f"--- ep{e}: t, TRAIN(hq, hinge, dist, eef_pos, handle_to_eef) | TARGET(hq, hinge, dist, eef_pos)")
    for t in range(14,40,2):
        a=o_tr[e,t]; b=o_tg[e,t]
        print(t, f"{a[13]:+.4f} {a[6]:+.4f} {np.linalg.norm(a[10:13]):.3f}", a[49:52].round(3), a[10:13].round(3), "|", f"{b[13]:+.4f} {b[6]:+.4f} {np.linalg.norm(b[10:13]):.3f}", b[49:52].round(3), "act7", f"{a_tr[e,t,7]:.2f} {a_tg[e,t,7]:.2f}", "grip", a[60:62].round(3), b[60:62].round(3))
```