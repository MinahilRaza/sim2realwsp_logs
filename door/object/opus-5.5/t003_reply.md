HYPOTHESIS: The target differs in door/handle dynamics that only matter once the gripper touches the handle (e.g. handle stiffness/friction, latch threshold, or door mass/hinge friction), since paired trajectories are identical until contact.

Paired trajectories are bit-identical through step 10 and differ by step 20, with handle_qpos already differing by 0.026 rad. Free-arm dynamics therefore look unchanged, and the change appears at contact. I'll locate the exact first divergent step per episode and the first field to diverge there. I'll also summarise handle_qpos and hinge_qpos over time in both sets. If handle_qpos diverges first, that would confirm a change in handle/latch dynamics; if joints diverge first without handle motion, that would point at contact or arm properties.

```python
first = []
for e in range(20):
    d = np.abs(O_tg[e]-O_tr[e])
    t = np.argmax(d.max(1)>1e-6)
    fields = [k for k,s in OBS_FIELDS.items() if d[t,s].max()>1e-6]
    first.append(t)
    hq_tr, hq_tg = O_tr[e,t-1:t+2,13], O_tg[e,t-1:t+2,13]
    print(e, 't*',t, fields[:8], 'handle_q tr',hq_tr.round(4),'tg',hq_tg.round(4), 'succ tr/tg', tr['success'][e], tg['success'][e])
```