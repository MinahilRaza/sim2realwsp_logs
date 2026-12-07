HYPOTHESIS: the target has lower finger–handle friction (or weaker grasp), so under pull load the handle slides out of the fingers; the policy's gripper command dithers in sign during grasp/turn and pull (mean ≈0, 43–63% positive), which only produces a firm grasp when friction is high

The per-step regression was uninformative because the fingers open during the first 20 steps regardless of the instantaneous command, which suggests the gripper controller integrates the command (robosuite-style: ctrl += speed·sign(a), a remembered detail I must verify against the data). I will test that model: compare the finger position with the cumulative sum of sign(a[7]) in the first 40 steps of several episodes, and estimate the effective speed. Knowing whether the gripper is sign-integrating matters for the fix: if so, the fraction of positive commands (not their magnitude) determines grip force, and a modest positive bias of the gripper output would make the fingers clamp fully.

```python
for e in [0,3,7]:
    o=tr['obs'][e]; a=tr['actions'][e]
    cs=np.cumsum(np.sign(a[:,7]))
    print('ep',e)
    print(' t   a7    cumsign  qpos')
    for t in range(0,46,3):
        print(f'{t:3d} {a[t,7]:+.2f} {cs[t]:+5.0f} {o[t,60]:.4f}')
```