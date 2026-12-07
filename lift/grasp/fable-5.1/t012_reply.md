HYPOTHESIS: the target cube–finger contact is stiff (no finger sinking), so the grasp is held only by the finger position controller at the cube surface, and the chattering gripper command (±1 alternating) is only marginally sufficient; the policy's lift/hold behaviour depends on grasp observations (finger positions, cube offset) that look different in the target, causing hovers and releases.

The gripper command chatters between −1 and +1 on consecutive steps in both environments, and the fingers respond to the running average (an integrated target), so short negative dips do not open the fingers immediately; in training the fingers nonetheless keep sinking into the cube (soft contact) while in the target they stop exactly at the surface. To see how the cube is actually lost in the target I will locate the is_success transitions in target episodes 0 and 8 (held 258 and 263 steps, versus 395/352 in training) and print the gripper command, finger positions, cube and eef heights around the loss, which should reveal whether the loss is a release (fingers open), a slip (fingers constant, cube drops) or a lowering of the arm (eef goes down with the cube).

```python
for i in [0,8,18]:
    s = tg['is_success'][i].astype(int)
    trans = np.where(np.diff(s)!=0)[0]+1
    print(f'target ep{i} transitions at', trans, ' train transitions', np.where(np.diff(tr['is_success'][i].astype(int))!=0)[0]+1)
    for t in trans[1:3]:
        print(gstep(tg,i,max(t-12,0),min(t+6,500)).to_string(index=False))
```