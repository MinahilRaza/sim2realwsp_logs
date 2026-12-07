HYPOTHESIS: the target gripper's finger actuator is weaker, so the pinch yields under load (finger 1 pushed to its open stop during the pull) and the grasp/turn phase is less reliable; the policy's dithering gripper command leaves the fingers only partially driven (reconstructed command state ≈0 during turn, ≈0.6 during pull), so it does not use the force it has

The reconstructed sign-integrated gripper state hovers near 0 during the turn and ~0.6 during the pull in both environments (saturated in only 16–25% of pull steps), so the policy never commits to a full-force grasp; in training the stronger gripper tolerates this. Because the target failures (eps 5, 14) occur in the grasp/turn phase, I now examine both finger joints, the handle angle and the eef–handle offset in those episodes against their training twins and against the training failures (eps 9, 11), to see whether the weaker gripper changes how the fingers seat on the lever (e.g. finger pushed back by the lever, lever slipping out while turning).

```python
def show(o,a,t0,t1,step=5):
    print('  t | q0     q1      | a7    | handle | hx hy hz | hinge | eefz')
    for t in range(t0,t1,step):
        print(f'{t:3d} | {o[t,60]:.4f} {o[t,61]:+.4f} | {a[t,7]:+.2f} | {o[t,13]:+.3f} | {np.round(o[t,10:13],3)} | {o[t,6]:.3f} | {o[t,51]:.3f}')
for e in [5,14]:
    print('=== target ep',e); show(tg['obs'][e],tg['actions'][e],30,130,5)
    print('=== train ep',e); show(tr['obs'][e],tr['actions'][e],30,130,5)
```