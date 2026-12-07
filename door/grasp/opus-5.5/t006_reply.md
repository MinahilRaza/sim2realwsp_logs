HYPOTHESIS: The target gripper is weaker and slower. Finger speed is capped at about 0.050 m/s (maximum |gripper_qvel| 0.053 in target versus 0.157 in training), and while the handle is held the fingers yield all the way to one side, settling at [0.040, 0.000] instead of about [0.026, -0.008]. The policy then sees out-of-distribution gripper observations and gets a weaker hold on the handle, which derails the turn-and-pull in some episodes.

Every target episode shows the speed cap near 0.050 m/s for both closing and opening, so this is a systematic actuator change and not noise. Late in the episode, 17 of the 20 target episodes have finger 1 at its open limit (0.040) and finger 2 at its closed limit (0.000). The gap between the fingers is about the same as in training (~0.04, the handle thickness), but the grasp centre has shifted fully to one side. That means the fingers can't resist the lateral load, which suggests a lower gripper force limit. Next I'll trace the three failed target episodes (1, 5, 14) against their training twins every 10 steps. The traces will show handle distance, handle angle, hinge angle, finger positions and the a7 and arm commands, so I can see where each one goes wrong. If the failures start with the gripper behaving differently, for example the policy reopening it or the handle slipping, the gripper explanation holds.

```python
def trace(i, steps=range(0,500,10)):
    print(f'ep {i}  (train | target)')
    for t in steps:
        r = []
        for Ob,Ac in [(O,A),(Ot,At)]:
            d = np.linalg.norm(Ob[i,t,h2e]); 
            r.append(f'd{d:.3f} hq{Ob[i,t,13]:+.2f} hg{Ob[i,t,6]:.2f} g[{Ob[i,t,60]:.3f},{Ob[i,t,61]:.3f}] a7{Ac[i,t,7]:+.2f}')
        print(f' t{t:3d} ', r[0], ' | ', r[1])
trace(5, range(0,260,10))
```