HYPOTHESIS: the handle (latch) joint behaves differently in the target—its angle changes before any contact (at ~10 cm distance), so its spring/damping/rest position differs, which changes what the policy sees and how turning plays out

The earliest substantive divergence is almost always in handle_qpos, and in several episodes (0, 7, 8, 17, 18) it occurs at t≈18–26 when the gripper is still ~10 cm from the handle, i.e. without contact. So the handle moves on its own in the target: a different spring (stiffness/rest angle), damping, or gravity acting on the lever. I will print the handle angle over the first 60 steps for several episodes in both environments, and the handle's long-run behaviour after release, to characterise the handle dynamics (free motion, rest angle, return rate).

```python
for e in [0,7,8,17]:
    o1,o2 = tr['obs'][e], tg['obs'][e]
    print(f'ep {e} handle tr:', np.round(o1[0:60:3,13],3))
    print(f'ep {e} handle tg:', np.round(o2[0:60:3,13],3))
# release behaviour: after the door is open, does the handle angle return? 
for e in [2,4,12]:
    o1,o2 = tr['obs'][e], tg['obs'][e]
    print(f'ep {e} handle late tr:', np.round(o1[150:500:25,13],3), 'grip', np.round(o1[150:500:50,60],3))
    print(f'ep {e} handle late tg:', np.round(o2[150:500:25,13],3), 'grip', np.round(o2[150:500:50,60],3))
```