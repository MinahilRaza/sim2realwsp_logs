HYPOTHESIS: In the target the handle resists turning (stiffer spring, more friction or damping). The policy turns it only to ~0.9–1.0 rad instead of the full ~1.57 rad, and the policy's later behaviour, which depends on the handle being fully turned, never triggers the door pull.

The handle does turn in the target, reaching 0.5 rad at about the same time (~step 90). But it plateaus at 0.75–1.07 rad in 16/18 failures, versus 1.57 in training. The 2 target successes (e1, e19) reach 1.57. Mean distance to the handle afterwards is larger (0.05 vs 0.025 m) and the gripper is closed less. Next I'll print the hidden columns (hinge, open time) and time courses of handle angle, hinge angle, distance and gripper for a few paired episodes. That should tell me whether the handle springs back, the gripper slips off, or the arm stops pushing. If handle_qpos rises and then decays while the eef moves away, the handle is likely spring-loaded or heavy and the policy loses grip.

```python
s_tr = summ(O_tr,A_tr,range(20)); s_tg = summ(O_tg,A_tg,range(20))
print(pd.concat([s_tr[['maxhinge','t_open','final_hinge']].add_prefix('tr_'), s_tg[['maxhinge','t_open','final_hinge']].add_prefix('tg_')],axis=1).T)
for e in [0,3,1]:
    print('episode',e)
    for t in list(range(60,200,10))+[250,300,400,499]:
        print(t, 'tr hq %.3f hg %.3f d %.3f g %.2f a7 %.2f |' % (O_tr[e,t,13],O_tr[e,t,6],np.linalg.norm(O_tr[e,t,10:13]),O_tr[e,t,60],A_tr[e,t,7]),
              'tg hq %.3f hg %.3f d %.3f g %.3f a7 %.2f' % (O_tg[e,t,13],O_tg[e,t,6],np.linalg.norm(O_tg[e,t,10:13]),O_tg[e,t,60],A_tg[e,t,7]))
```