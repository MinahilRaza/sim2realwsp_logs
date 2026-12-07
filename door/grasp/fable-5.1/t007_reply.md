HYPOTHESIS: unknown (free-space arm dynamics are identical, so the change lies in the door/handle interaction: the handle turns less reliably and the door drifts back once opened)

The realised joint displacement per commanded unit is the same in both environments (0.15/0.15, 0.153/0.152, …), so controller and arm are unchanged; the few-1e-4 differences at step 4 are just numerical. Therefore the environment change must be in the door assembly—handle/latch resistance, door mass/hinge damping or spring, or contact friction. I will inspect the handle-turning phase in the failing target episodes 5 and 14 against their training twins: handle angle, gripper–handle distance, gripper finger opening, and eef position over time, to see whether the gripper slips off the handle (distance grows while the arm moves) or whether the handle simply does not rotate under the same arm motion (higher handle resistance).

```python
for e in [5,14,7]:
    o1,o2 = tr['obs'][e], tg['obs'][e]
    print(f'--- ep {e}')
    print(' t  | handle tr / tg | dist tr / tg | grip tr / tg | eef_z tr / tg | eef_y tr/tg | hinge tr/tg')
    for t in range(40, 200, 8):
        print(f'{t:3d} | {o1[t,13]:6.3f} {o2[t,13]:6.3f} | {np.linalg.norm(o1[t,10:13]):.3f} {np.linalg.norm(o2[t,10:13]):.3f} | {o1[t,60]:.4f} {o2[t,60]:.4f} | {o1[t,51]:.3f} {o2[t,51]:.3f} | {o1[t,50]:.3f} {o2[t,50]:.3f} | {o1[t,6]:.3f} {o2[t,6]:.3f}')
```