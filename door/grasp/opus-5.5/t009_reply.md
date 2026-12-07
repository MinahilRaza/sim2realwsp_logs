HYPOTHESIS: The target gripper's fingers are force- or speed-limited (about 0.05 m/s). This slows and changes how the fingers open and close while the hand approaches the handle, which sometimes leaves the policy in a "hover with open gripper" state where it never closes on the handle. The handle turn itself works normally once the handle is grasped.

The turn statistics settle the handle question. Whenever the grasp forms normally, turning takes the same 65–90 steps in both environments, with the same hand distance (~0.015) and finger posture. So the handle and latch mechanics are unchanged. Both target failures that never turned the handle (episodes 5 and 14) match the training failures 9 and 11: gripper open (~0.039/-0.039), hand hovering 3.5–5 cm from the handle, a7 negative. This is an attractor the policy already has in training, and the target reaches it more often. Several successful target episodes were also delayed at this stage: episode 7 started turning at step 130 versus 66, episode 9 at 393. Next I'll look at the grasp approach step by step in episodes 7 and 14 (target versus training): the 3D hand-handle offset, finger positions and velocities, a7, and the arm action norm. The aim is to see how the slower gripper pushes the policy into the hover state. If the divergence begins exactly when the fingers lag behind the commanded opening or closing, the cause is the gripper speed.

```python
def trace2(i, steps):
    print(f'ep {i}  (train | target)')
    for t in steps:
        r=[]
        for Ob,Ac in [(O,A),(Ot,At)]:
            v = Ob[i,t,h2e]
            r.append(f'h2e[{v[0]:+.3f},{v[1]:+.3f},{v[2]:+.3f}] hq{Ob[i,t,13]:.2f} g{Ob[i,t,60]:.3f},{Ob[i,t,61]:+.3f} gv{Ob[i,t,62]:+.3f} a7{Ac[i,t,7]:+.2f}')
        print(f' t{t:3d}', r[0], '|', r[1])
trace2(7, range(30,140,4))
```