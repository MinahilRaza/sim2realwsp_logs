HYPOTHESIS: in the target the grasp loses symmetry during the pull. Finger 1 is pushed all the way to its open limit and the handle ends 1.3 cm off the gripper centre. This is systematic across target episodes (q1 = 0.0399 ± 0.0008 against 0.0235 ± 0.0066 in training).

I'll find when in the episode the target grasp configuration departs from training. For some matched episodes I'll print finger positions, the handle offset in y, handle angle, hinge angle and a7 through the reach, turn and pull phases.

```python
np.set_printoptions(linewidth=250, precision=4, suppress=True)
def show(O,A,i,ts):
    print(" t     ",ts)
    print(" q1    ",O[i,ts,60]); print(" q2    ",O[i,ts,61])
    print(" h2e_y ",O[i,ts,11]); print(" h2e_x ",O[i,ts,10]); print(" h2e_z ",O[i,ts,12])
    print(" handle",O[i,ts,hq]); print(" hinge ",O[i,ts,hg]); print(" a7    ",A[i,ts,7])
ts=np.arange(40,260,12)
for i in [0,4]:
    print("== train ep",i); show(O_tr,A_tr,i,ts)
    print("== target ep",i); show(O_tg,A_tg,i,ts)
```