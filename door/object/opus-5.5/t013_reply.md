HYPOTHESIS: Unclear. In-distribution, the target handle turns exactly as the training model predicts, so handle stiffness/friction is not the main change. The change must lie in another contact property (handle's lower range limit, gripper/handle contact or friction, latch/door), and it pushes the arm into states the policy never saw.

Restricted to target transitions that resemble training states, handle rotation matches predictions in every angle bin (e.g. 0.4–0.6 rad: 0.0116 actual vs 0.0122 predicted). The big deficit comes only from out-of-distribution, stalled target states. The cleanest evidence is the first contact step t*, where paired episodes have identical state and action history. I'll print the exact per-field differences at t* and t*+1 (handle, hinge, joints, eef, gripper) for several episodes. That shows what the environment did differently at the moment of contact. If the target handle resists upward/negative rotation that the training handle allowed, the handle's lower limit or a spring around 0 is the change; finger or eef differences without handle differences would instead point to contact friction.

```python
np.set_printoptions(suppress=True, linewidth=200)
for e in [0,3,5,7,8,17,18,19]:
    t=first[e]
    print('ep',e,'t*',t)
    for tt in [t, t+1, t+3]:
        dd = O_tg[e,tt]-O_tr[e,tt]
        print('  t',tt,'dhq %.4f dhinge %.4f'%(dd[13],dd[6]),'d_eef',(dd[49:52]*1000).round(2),'mm d_jp',(dd[14:21]*1000).round(2),'mrad d_grip',(dd[60:62]*1000).round(2),
              ' tr hq %.4f tg hq %.4f'%(O_tr[e,tt,13],O_tg[e,tt,13]))
    print('  rel handle_to_eef at t*-1', O_tr[e,t-1,10:13].round(4), 'grip', O_tr[e,t-1,60:62].round(4), 'a', A_tr[e,t-1].round(2))
```