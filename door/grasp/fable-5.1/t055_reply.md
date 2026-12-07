HYPOTHESIS: in the target the hand ends up displaced sideways from the handle grip point (3.6 cm vs 1 cm in y) with the fingers fully open, so the hooked pull loses the handle; the cause may be a different handle geometry (lever length / grip-site offset) in the target.

In target ep 1 during the pull the hand sits 3.6 cm from the handle in y (train: 1 cm) with the fingers fully open; the hand keeps moving in the pull direction while the door stops following and drifts back — the handle slipped out of the open fingers. The policy's placement relative to the handle must have been produced from the observed handle position, so I now test whether the handle geometry itself differs: the vector handle_pos − door_pos in both environments as a function of handle angle and hinge angle (same door yaw in matched episodes, identical at t=0). A different lever length or site offset would show up as a different handle_pos trajectory for the same angles.

```python
def rel_handle(O):
    # returns arrays of hq, hz, (handle_pos-door_pos) 
    r=O[:,:,3:6]-O[:,:,0:3]
    return O[:,:,13].ravel(), O[:,:,6].ravel(), r.reshape(-1,3)
for O,lab_ in [(tr['obs'][:20],'train'),(tg['obs'],'target')]:
    hq,hz,r=rel_handle(O)
    for lo,hi in [(-0.05,0.05),(0.45,0.55),(0.95,1.05),(1.5,1.6)]:
        m=(hq>lo)&(hq<hi)&(hz<0.02)
        print(lab_, f"hq in ({lo},{hi}), hz<0.02: n={m.sum()} rel handle mean {r[m].mean(0).round(4)} std {r[m].std(0).round(4)} | norm {np.linalg.norm(r[m],axis=1).mean():.4f}")
# at t=0 door frames identical? check door_pos and handle_pos at t=0 for first 3 eps
print(O_tr[:3,0,0:6].round(4)); print(O_tg[:3,0,0:6].round(4))
```