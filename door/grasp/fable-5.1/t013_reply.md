HYPOTHESIS: in the target the handle slips in the gripper during the pull (lower handle–finger friction or weaker grasp): the hinge rotates ~25% less per metre of eef travel, the fingers end fully closed (0.040, handle lost) in every target episode, and slipping during grasp/turn causes outright failures

The pull-phase numbers are systematic: hinge angle gained per metre of eef motion is 1.75–1.95 rad/m in most target episodes versus 2.4–2.48 in training (training population mean 2.32, min 1.89), and the final finger position is 0.040 (closed on nothing) in all 18 target episodes that reached the pull phase versus 0.013–0.038 in training (fingers still around the handle). During the turn phase, geometry and finger opening are identical, so the handle size is unchanged; what differs is that the handle escapes the fingers under load. I will now look step by step at a pull (ep 4) in both environments—hinge, eef motion, handle-to-eef offset, finger position and gripper command—to see when and how the handle slides out and how the policy reacts (e.g. whether it stops pulling or keeps commanding).

```python
e=4
for name,o,a in [('train',tr['obs'][e],tr['actions'][e]),('target',tg['obs'][e],tg['actions'][e])]:
    hq=o[:,13]; t0=np.argmax(hq>1.5)
    print(name, 'ep',e,'t_turn',t0)
    print(' t | hinge | handle | h2eef x y z | dist | grip | gact | eef x y z')
    for t in range(t0-4, t0+40, 2):
        print(f'{t:3d} | {o[t,6]:.3f} | {hq[t]:.3f} | {np.round(o[t,10:13],3)} | {np.linalg.norm(o[t,10:13]):.3f} | {o[t,60]:.4f} | {a[t,7]:+.2f} | {np.round(o[t,49:52],3)}')
```