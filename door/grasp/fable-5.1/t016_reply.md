HYPOTHESIS: the target has lower finger–handle friction (or weaker grasp) so the handle slides out of the fingers under pull load; the gripper command convention and controller dynamics need to be pinned down before I can decide how to make the grasp firmer

The integrating-controller test gave mixed results: during the first ~30 steps positive commands drive the fingers from 0.021 to ~0.001, while late in the target episodes continuously positive commands leave the fingers at 0.040, and negative commands move the fingers up (0.008→0.028 in 9 steps). So the finger position does not follow the command sign monotonically, which means the fingers are in contact in at least one of these regimes. I will print, for one training and one target episode at 10-step resolution over the whole episode, the finger position and velocity, the gripper command, the handle offset and the hinge, to establish which finger value corresponds to open/closed and when the fingers are blocked by the handle or door.

```python
e=2
for name,o,a in [('train',tr['obs'][e],tr['actions'][e]),('target',tg['obs'][e],tg['actions'][e])]:
    print(name,'ep',e)
    print('  t | qpos0  qpos1 | qvel0 | a7 (mean over prev 10) | dist | handle | hinge')
    for t in range(0,500,15):
        print(f'{t:3d} | {o[t,60]:.4f} {o[t,61]:+.4f} | {o[t,62]:+.4f} | {a[t,7]:+.2f} ({a[max(0,t-10):t+1,7].mean():+.2f}) | {np.linalg.norm(o[t,10:13]):.3f} | {o[t,13]:.3f} | {o[t,6]:.3f}')
```