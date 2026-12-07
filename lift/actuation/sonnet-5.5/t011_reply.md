HYPOTHESIS: the target applies all 8 action dimensions 2 control steps late (gripper and arm), and the arm tracks softly (effective kp about 25 instead of 50, or a similar reduction). The policy assumes immediate, stiffer tracking, so it mistimes the grasp and lift.

The gripper channel is exactly the training response shifted by 2 steps, so delay is exactly 2 there. The arm's one-step fit is best with delay 2 and kp about 25 (joint 0 rmse 0.38e-4), so I take the arm to be delayed and softened. Before designing the fix I need to see how failures arise: which phase breaks (approach, grasp timing, lift height). I'll look at the timelines of the failed target episodes against their matched training episodes.

```python
np.set_printoptions(linewidth=200, suppress=True)
def show(e, ts):
    print(f"--- ep {e}  (train success {tr['success'][e]}, target success {tg['success'][e]})")
    print(" t  | TRAIN: dist  cubez  a7  finger | TARGET: dist  cubez  a7  finger  a1  a3")
    for t in ts:
        dtr=np.linalg.norm(O_tr[e,t,7:10]); dtg=np.linalg.norm(O_tg[e,t,7:10])
        print(f"{t:4d} | {dtr:.3f} {O_tr[e,t,2]:.3f} {A_tr[e,t,7]:+.2f} {O_tr[e,t,56]:.4f} | {dtg:.3f} {O_tg[e,t,2]:.3f} {A_tg[e,t,7]:+.2f} {O_tg[e,t,56]:.4f}  {A_tg[e,t,1]:+.2f} {A_tg[e,t,3]:+.2f}")
show(4, list(range(60,200,6)))
show(2, list(range(60,200,8))+[300,499])
```