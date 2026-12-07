HYPOTHESIS: the +1 cm world-x bias (plus 3 mm noise) on the observed handle position makes the policy place the end-effector ~1 cm off along the lever, so the fingers often only graze the lever (handle turns 0.1–0.25 rad) or need many retries.

The snapshot comparison was too noisy (small handle bumps trigger the threshold), so I will print the full time courses at 10-step resolution for a matched pair (ep 7: train success, target failure) and ep 0 (delayed success): eef position relative to the door, observed handle offset, handle angle, hinge angle, gripper finger opening and gripper command. This should reveal the approach strategy (does it come from above and press down, or hook from the side) and where exactly the target trajectory deviates (expected: eef x is ~1 cm larger relative to the door when it reaches the handle height, and the lever is missed).

```python
def course(o, a, e, steps):
    ed = eef_rel_door(o[e]); hd = o[e][:,F['handle_pos']]-o[e][:,F['door_pos']]
    hq = f(o[e],'handle_qpos')[:,0]; hg = f(o[e],'hinge_qpos')[:,0]; gq = f(o[e],'gripper_qpos')
    for t in steps:
        print(f"t={t:3d} eef-door {ed[t]} hdl-door {hd[t]} hq {hq[t]:6.3f} hinge {hg[t]:6.3f} grip {gq[t]} a7 {a[e,t,7]:5.2f} a0:7 {a[e,t,:7]}")
steps = list(range(0,160,10))
print("TRAIN ep7"); course(o_tr, tr['actions'], 7, steps)
print("TARGET ep7"); course(o_tg, tg['actions'], 7, steps)
```