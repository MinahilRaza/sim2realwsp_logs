HYPOTHESIS: unknown

Target success is 10% vs 94% in training, and most target returns are ~85-110 (consistent with reaching the handle but never turning it / opening the door). I will now compare matched episodes at step 0 to see if the initial observations differ (static difference such as door geometry or handle offset), and then trace key quantities over time (handle_qpos, hinge_qpos, distance to handle, gripper) to see at which phase the target episodes stall. If step-0 observations are identical, the difference must be in dynamics (e.g. latch stiffness, handle requires more torque, door friction).

```python
o_tr = tr['obs']; o_tg = tg['obs']; a_tr = tr['actions']; a_tg = tg['actions']
print("step-0 obs diff (max abs over 20 matched eps), per field:")
for k,s in OBS_FIELDS.items():
    d = np.abs(o_tr[:20,0,s]-o_tg[:20,0,s]).max()
    print(f"{k:18s} {d:.5f}   train0={o_tr[0,0,s].round(4)}  target0={o_tg[0,0,s].round(4)}")
```