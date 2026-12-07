HYPOTHESIS: A 2-step (100 ms) action delay breaks the policy's fast feedback loops (joint velocity and acceleration, gripper state), producing step-to-step action chatter and mistimed grasps; pure position look-ahead helps little because the failures come from these high-frequency loops and the grasp sequence rather than slow tracking.

The look-ahead edit is exactly equivalent to running the original network on the extrapolated observation (max difference 3e-14). But it barely improves the match to the ideal delayed action: arm MAE goes from 0.388 to 0.373 overall and grasp-phase MAE from 0.39 to 0.36, while the gripper gets slightly worse. The ideal-action target π(o[t+2]) itself differs strongly from π(o[t]) during grasp and hold (MAE 0.39-0.47), which means the policy's actions fluctuate heavily from step to step. A 2-step delay interacts badly with exactly that kind of high-frequency behaviour. Before going further I need to see the grasp sequence directly. I'll print matched training and target timelines (episode 2, a target failure) around the grasp: gripper command, finger opening, gripper-to-cube offset, eef and cube height, and a joint-action trace. That should show whether the failure comes from mistimed closing, oscillation, or re-opening.

```python
def show(d, e, t0, t1, step=2):
    o=d['obs'][e]; a=d['actions'][e]
    rows=[]
    for t in range(t0,t1,step):
        rows.append([t, a[t,7].round(2), (o[t,56]-o[t,57]).round(4), *(o[t,7:10]*100).round(2), o[t,47].round(4), o[t,2].round(4), *a[t,[1,3,5]].round(2)])
    return pd.DataFrame(rows, columns=['t','a7','open','g2c_x','g2c_y','g2c_z(cm)','eefz','cubez','a1','a3','a5']).to_string(index=False)
print('TRAIN ep2'); print(show(tr,2,70,130))
print('TARGET ep2'); print(show(tg,2,100,170))
```