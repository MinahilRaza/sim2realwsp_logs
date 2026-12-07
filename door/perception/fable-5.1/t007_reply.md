HYPOTHESIS: the +1 cm world-x bias (plus 3 mm noise) on the observed handle position makes the policy place the end-effector ~1 cm off along the lever/door direction, so in some episodes the fingers slip past or barely catch the lever (handle turns only 0.1–0.25 rad) and in others the turn is greatly delayed.

In the five target failures the observed minimal handle distance is 0.038–0.047 m and the handle only turns 0.10–0.25 rad, while successful episodes get within ~1 cm and turn 1.57 rad; three target successes needed 230–270 steps to begin turning (vs ~75 in training). The gripper command is positive from step 0, so the policy apparently keeps the gripper closed and uses it to press/hook the lever. Next I will look at the eef trajectory relative to the handle around the turning phase in training successes vs target failures, in world coordinates relative to the (clean) door_pos, to see along which axis the miss occurs and whether the eef indeed ends up ~1 cm displaced in x relative to the true handle.

```python
def eef_rel_door(o): return -f(o,'door_to_eef_pos')  # eef - door
print("gripper action stats train:", tr['actions'][:,:,7].min(), tr['actions'][:,:,7].mean(), " gripper_qpos range", f(tr['obs'],'gripper_qpos').min(), f(tr['obs'],'gripper_qpos').max())
# eef position relative to door at the moment handle begins turning (train successes)
for e in [0,1,5,7,9,19]:
    ot, og = o_tr[e], o_tg[e]
    hq_t = f(ot,'handle_qpos')[:,0]; hq_g = f(og,'handle_qpos')[:,0]
    tt = np.argmax(np.abs(hq_t)>0.05) ; tg_ = np.argmax(np.abs(hq_g)>0.05) if (np.abs(hq_g)>0.05).any() else np.argmin(np.linalg.norm(f(og,'handle_to_eef_pos'),axis=1))
    print(f"ep{e}: train t={tt} eef-door {eef_rel_door(ot)[tt]} handle-door(true) {off_tr[e,tt]} | target t={tg_} eef-door {eef_rel_door(og)[tg_]} handle-door(obs,smoothed) {off_tg[e,max(0,tg_-5):tg_+5].mean(0)} hq_target_max {np.abs(hq_g).max():.2f}")
```