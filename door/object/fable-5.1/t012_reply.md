HYPOTHESIS: the target handle has a strong restoring (spring) torque that the training handle lacks, so the handle springs back up as soon as the gripper's pressure weakens; the policy, trained where the handle stays down once turned, loses the handle during the turn/pull and the door re-latches.

The free-handle statistics confirm a restoring torque in the target: when the gripper is >6 cm away the handle returns at -0.01 to -0.09 rad/step toward ~0.05-0.09 rad, whereas in training a displaced handle barely moves (-0.0004 rad/step, friction-held). In 16/18 target failures the handle peaks at 0.75-1.08 rad and then returns to ~0.05 within 40-60 steps. Before designing a fix I want to pin down the lever geometry (which also matters for the approach-contact difference): I will check how the handle site moves relative to the door body as handle_qpos changes (lever arm and axis) in training, and where the eef sits relative to the site at different handle angles, in both environments.

```python
e=2
print("TRAIN ep2: hq, handle_pos-door_pos (xyz), eef-handle (xyz)")
for t in [40,80,110,140,170,200]:
    o=o_tr[e,t]; print(f"{o[13]:.2f}", (o[3:6]-o[0:3]).round(4), (-o[10:13]).round(4), "hinge", f"{o[6]:.2f}")
print("TARGET ep2")
for t in [40,80,110,140,170,200]:
    o=o_tg[e,t]; print(f"{o[13]:.2f}", (o[3:6]-o[0:3]).round(4), (-o[10:13]).round(4), "hinge", f"{o[6]:.2f}")
# fit lever: site offset in world as function of hq across all training steps with hinge<0.02
m=(o_tr[:,:,6]<0.02); off=(o_tr[:,:,3:6]-o_tr[:,:,0:3])[m]; hq=o_tr[:,:,13][m]
for lo,hi in [(-0.05,0.05),(0.45,0.55),(0.95,1.05),(1.5,1.6)]:
    mm=(hq>lo)&(hq<hi); print(f"hq~{(lo+hi)/2}: site-door offset mean", off[mm].mean(0).round(4), "n", mm.sum())
```