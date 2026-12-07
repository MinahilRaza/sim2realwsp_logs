HYPOTHESIS: in the target environment the handle/latch is harder to turn (or the fingers slip on it), so the policy's push on the handle is less effective: handle turning is slower, in some episodes stalls short of the 90° latch release (ep14: 0.91 rad; ep5: 0.20 rad), and the eef ends up ~1 cm farther from the handle.

The failures are all in the handle-turning phase: ep5 never gets close (min d 3.5 cm vs 1.6 cm) and turns the handle only 0.2 rad, ep14 turns to 0.91 rad (latch needs ~1.57), ep9 turns only at step 462, and ep1 opens past 0.3 but the door drifts back to 0.27. Across all target episodes the handle turns slower and the fingers end fully open (0.04). To identify the physical change, I will compare the handle angle against the eef position relative to the handle during the turning phase in matched episodes: if the eef is at the same place but the handle turns less, the handle is stiffer/heavier; if the eef is displaced (e.g. slips off the lever), it is a contact/friction change. I'll also look at the gripper action and finger positions.

```python
def show(e, lo, hi, step):
    for lab, o, a in [('tr', otr, atr), ('tg', otg, atg)]:
        print(f'--- ep{e} {lab}')
        for t in range(lo, hi, step):
            hq = fld(o[e], 'handle_qpos')[t, 0]; h = fld(o[e], 'hinge_qpos')[t, 0]
            rel = fld(o[e], 'handle_to_eef_pos')[t]; g = fld(o[e], 'gripper_qpos')[t]
            print(f't{t:3d} handle {hq:6.3f} hinge {h:6.3f} h2e {rel.round(3)} grip {g.round(3)} a7 {a[e][t,7]:+.2f} a[:3] {a[e][t,:3].round(2)}')
show(5, 30, 170, 10)
```