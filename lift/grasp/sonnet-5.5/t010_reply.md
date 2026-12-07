HYPOTHESIS: the target's gripper responds differently to the close command (slower or weaker finger closing, or a delay), which only shows once the gripper first closes at step 80-100, so the grasp happens at a different height or pose and the cube yaw self-alignment differs by about 10°.

Free-space gripper dynamics at distance > 5 cm from the cube show no difference, but those steps are mostly open-and-idle fingers, so that check is weak. The better test is the closing event itself. I'll print finger positions and velocities together with the gripper action around the first closing for matched episodes, while the actions are still identical in both environments. A differing finger response to identical commands would confirm a gripper actuation change.

```python
def show_close(e, n=12):
    a = A_tr[e,:,7]
    t0 = np.argmax(a>0.3)
    # last step where actions identical
    same = np.where(np.abs(A_tr[e]-A_tg[e]).max(1)>1e-6)[0]
    tdiv = same[0] if len(same) else 999
    print(f'ep{e} first close step {t0}, first action divergence {tdiv}')
    for t in range(t0-2, min(t0+n, tdiv+1)):
        print(t, 'a7', A_tr[e,t,7].round(3), A_tg[e,t,7].round(3),
              '| q56', O_tr[e,t,56].round(4), O_tg[e,t,56].round(4), '| q57', O_tr[e,t,57].round(4), O_tg[e,t,57].round(4),
              '| v56', O_tr[e,t,58].round(4), O_tg[e,t,58].round(4), '| v57', O_tr[e,t,59].round(4), O_tg[e,t,59].round(4))
for e in [15,1,3,9]:
    show_close(e)
```