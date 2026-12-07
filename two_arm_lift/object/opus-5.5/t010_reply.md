HYPOTHESIS: The target pot's body is larger (half-size ≈0.084 vs 0.07 m), so the handles and rim are 2.8 cm higher and the handles 1.4 cm further out. The policy's mostly absolute approach path brings the gripper in too low and too far inboard, and it jams against the handle loop: it keeps commanding out and down but cannot move, so it never reaches a grasp pose and never closes.

In target failures during steps 45–150, robot0 is commanded ≈ +18 mm/step outward and −14 mm/step down (target offsets) and moves ≈ 0, and robot1 behaves the same way. In training the same window shows the lift (commanded up, actual up). So the policy still "wants" the handle and is physically blocked, which rules out the idea that it stops of its own accord. Before designing a fix I need to know whether there is a second difference, such as a heavier, bigger pot that would affect the lift once the grasp succeeds. Next I'll compare lift dynamics in target successes against training: time from first double-grasp to success, pot height during the hold, final heights, and commanded vs actual upward motion while both handles are grasped. Similar lift rates would mean geometry is the only problem. Much slower lift despite similar commands would indicate extra mass.

```python
def lift_stats(O, P, name):
    potz = O[..., 2]
    both = P[..., 2] & P[..., 3]
    out = []
    for e in range(len(O)):
        bs = np.where(both[e])[0]
        if len(bs)==0: out.append(None); continue
        out.append((bs[0], both[e].mean().round(2), potz[e, -1].round(3), np.percentile(potz[e, 300:], [10,50,90]).round(3)))
    return out
Ptr = tr['phases']; Ptg = tg['phases']
print('TRAIN (all 100): final pot z percentiles', np.percentile(tr['obs'][:, -1, 2], [10,25,50,75,90]).round(3))
print('pot bottom final above table train (cm)', np.percentile((tr['obs'][:, -1, 2]-0.07-0.8)*100, [10,25,50,75,90]).round(1))
print('target final pot bottom (cm)', ((To[:, -1, 2]-0.084-0.8)*100).round(1))
for e in range(20):
    ls_t = lift_stats(To[e:e+1], Ptg[e:e+1], 't')[0]; ls_r = lift_stats(Ro[e:e+1], Ptr[idx][e:e+1], 'r')[0]
    print(tseeds[e], S[e], 'TG', ls_t, ' TR', ls_r)
```