HYPOTHESIS: in the target environment the gripper fingers cannot close once they are fully open near the handle (2693 of 2935 sustained-close steps show the fingers at >0.038 and motionless, vs 0 in training), i.e. the gripper's closing authority is lost or blocked in the target, so the policy's hook grasp cannot form and the lever slips.

The handle is not bigger (minimum hand–handle distances are equal, 0.013 m), so the blocked fingers are not explained by geometry; and free-space finger motion is identical in both environments at the start of the episode. So I need to see exactly when the target gripper stops responding: for each target episode I'll find the first time the fingers reach ≥0.038 and whether any later close command moves them, and check whether finger closing from intermediate openings (0.02–0.035) still works in the target when the hand is near the handle — e.g. is the failure "stuck at the open limit" (a limit/dead-zone problem) or "no closing at all near the handle" (contact/force problem)?

```python
for e in range(20):
    g=O_tg[e,:,60]; a=A_tg[e,:,7]; d=np.linalg.norm(O_tg[e,:,10:13],axis=1)
    t_open=int(np.argmax(g>=0.038)) if (g>=0.038).any() else -1
    # after reaching full open, any 5-step window with a>0.3 all steps and g decrease?
    resp=[]
    if t_open>0:
        for t in range(t_open,495):
            if (a[t:t+5]>0.3).all():
                resp.append(g[t+5]-g[t])
    resp=np.array(resp)
    # closing from intermediate opening while near handle
    mid=[]
    for t in range(30,495):
        if 0.015<g[t]<0.035 and d[t]<0.05 and (a[t:t+3]>0.3).all(): mid.append(g[t+3]-g[t])
    mid=np.array(mid)
    print(f"ep {e:2d}: first full-open t={t_open:3d}  d at that time {d[t_open] if t_open>=0 else np.nan:.3f} | close-cmd windows after: n={len(resp):3d} min dg5={resp.min() if len(resp) else np.nan:+.5f} | mid-open close near handle: n={len(mid):3d} mean dg3={mid.mean() if len(mid) else np.nan:+.5f}")
```