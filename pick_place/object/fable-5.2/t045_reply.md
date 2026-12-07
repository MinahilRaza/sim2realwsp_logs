HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world, 0.919 instead of 0.956), and the policy's closing-while-diving macro is timed for the tall carton, so the fingers meet the short carton at or above its top edge unless a retry happens to land lower.

The carton-frame measurement supports the shorter top: two-pad contact reaches 7.6 cm above the origin in training but only 6.1 cm in the target. Above about 4.5 cm the target grasps are rare and their gaps are narrow (3.6-4.1 cm), which is the gable. The corrected matched-seed table shows first contact at grip-site height 0.937 in training (5.6 cm above the origin, 1.9 cm below the top). In the target it comes 6-16 steps later: at 0.890-0.903 in successes (2.3 cm below the top) and at 0.905-0.920 in failures (0.6 cm below the top). So the same macro lands near the top edge of the short carton, and the cases that descend further before the fingers meet it succeed. I now want the training-side timeline of the same seeds, to see whether the dive start, the dive speed and the partial-close/re-open pattern are the same in both environments. That tells me what sets the contact height in the policy's own computation (dive start altitude, close timing, or a retry loop) and whether any of those is a natural handle, compared with the close gate.

```python
def timeline(d, e, steps):
    obs = d['obs'][e]; act = d['actions'][e]; ph = d['phases'][e]
    gap = obs[:,60]-obs[:,61]; tilt = quat_tilt(obs[:,10:14])
    out=[]
    for t in steps:
        out.append(' %4d eefz %.3f h %+.3f rel %+.3f %+.3f %+.3f gap %.4f ag %+.2f mz %.3f tilt %4.1f %s'%(t,obs[t,51],obs[t,51]-obs[t,9],obs[t,0],obs[t,1],obs[t,2],gap[t],act[t,7],obs[t,9],tilt[t],''.join('X' if v else '.' for v in ph[t,:3])))
    return out
for s in (1, 4, 9):
    e = seeds.index(s); et = trseed.index(s)
    a = timeline(tr, et, range(70,128,3)); b = timeline(tg, e, range(70,128,3))
    print(f'=== seed {s}: TRAIN (success {bool(tr["success"][et])})'); print('\n'.join(a))
    print(f'=== seed {s}: TARGET (success {bool(tg["success"][e])})'); print('\n'.join(b))
```