HYPOTHESIS: unknown (initial states are identical, so the target differs in dynamics, not in observation layout or door placement)

Step-0 observations are bit-identical across the 20 matched pairs, so the target environment differs only in how the system responds to actions (dynamics). I will now trace matched episodes over time: distance to handle, handle_qpos, hinge_qpos, gripper state, and the step at which train vs target first diverge in observation. If the arm itself moves differently for the same action (joint_pos diverging before contact), the change is in the arm/controller; if divergence starts only after contact with the handle, the change is in the door/latch (e.g. handle stiffness, latch requiring a larger turn, door mass).

```python
def summarize(o, a, e, env):
    d = np.linalg.norm(o[e,:,10:13],axis=1); hq=o[e,:,13]; hinge=o[e,:,6]; g=o[e,:,60]
    print(f"{env} ep{e}: min dist {d.min():.3f} at {d.argmin()}, dist@100 {d[100]:.3f}, dist@499 {d[-1]:.3f} | handle_qpos max {hq.max():.3f} min {hq.min():.3f} | hinge max {hinge.max():.3f} final {hinge[-1]:.3f} | gripper_qpos range {g.min():.4f}-{g.max():.4f}")
for e in range(6):
    summarize(o_tr,a_tr,e,'TRAIN '); summarize(o_tg,a_tg,e,'TARGET')
# first divergence step in matched episodes
for e in range(20):
    diff = np.abs(o_tr[e]-o_tg[e]).max(axis=1)
    first = np.argmax(diff>1e-6) if (diff>1e-6).any() else -1
    adiff = np.abs(a_tr[e]-a_tg[e]).max(axis=1); firsta = np.argmax(adiff>1e-6) if (adiff>1e-6).any() else -1
    print(e, "first obs diff step", first, "first action diff step", firsta, "fields differing at that step:", [k for k,s in OBS_FIELDS.items() if np.abs(o_tr[e,first,s]-o_tg[e,first,s]).max()>1e-6])
```