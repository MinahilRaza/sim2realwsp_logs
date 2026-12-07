HYPOTHESIS: The gripper is the main thing that changed in the target environment. Under a sustained close command it closes much more slowly (about 11 steps to go from 0.075 to 0.06 m in the one clean case, vs 4–5 in training). The policy's timed grasp therefore closes on the carton too late, after the hand has already moved on, which tips the carton or loses it during the carry.

The fitted arm dynamics are nearly the same in both environments: per-joint action gains B are within about 10%, and A is slightly higher only for joints 1 and 6. So the arm controller is probably not the main change. The gripper closing statistics are contaminated by steady states: training spends many steps with a7 = +1 while the gap stays near 0.068. That fits robosuite's gripper integrating the sign of a7 into an internal command rather than following a7 directly (remembered behaviour, still to be checked against the data). I will look directly at the gripper step response in matched episodes: the gap, finger velocity and a7 for about 25 steps after the first sustained close command, in training vs target. A consistently slower or weaker approach to the closed gap in the target would confirm the gripper hypothesis. Identical gripper responses would refute it and send me back to the arm or carton.

```python
def first_close(d,e):
    a7=d['actions'][e,:,7]
    for t in range(1,400):
        if a7[t]>0.5 and (a7[t:t+6]>0.3).all(): return t
    return None
for s in [0,3,9,10,14,4,17,7,12,15]:
    i=int(np.where(tg['seed']==s)[0][0]); j=int(np.where(tr['seed']==s)[0][0])
    for nm,d,e in [('TR',tr,j),('TG',tg,i)]:
        t0=first_close(d,e); o=d['obs'][e]; g=o[:,60]-o[:,61]; a7=d['actions'][e,:,7]
        print(f"s{s:2d} {nm} t0={t0} g:", ' '.join(f"{x:.3f}" for x in g[t0:t0+16]), '| a7:', ''.join('+' if x>0 else '-' for x in a7[t0:t0+16]))
```