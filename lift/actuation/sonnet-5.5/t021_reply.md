HYPOTHESIS: the delayed, softer loop makes the low-gain joints (especially joint 2) behave differently, for example overshooting. Their velocities then take values the network never saw in training, and the network's gripper decision reads them as "arm has settled, close now". That is why it closes about 1 cm too high.

Swapping only joint 2's velocity to the matched training value lowers a7 by 0.155, joint 1's by 0.065, and the group swap explains almost the whole 0.27 shift. I need to see how joint 2's velocity and action actually evolve in each environment before choosing an edit, so next I'll compare qd2, a2 and joint 2's position trajectories over the approach.

```python
for e in (2,3,11):
    print(f"--- ep {e}: joint 2 (idx2): action a2, qd2, acc2, q2 ; TRAIN | TARGET")
    for t in range(30,130,6):
        print(f" t={t:3d} | a2 {A_tr[e,t,2]:+.2f} qd {O_tr[e,t,33]:+.3f} acc {O_tr[e,t,40]:+.2f} q {O_tr[e,t,12]:+.3f} d {np.linalg.norm(O_tr[e,t,7:10]):.3f} | a2 {A_tg[e,t,2]:+.2f} qd {O_tg[e,t,33]:+.3f} acc {O_tg[e,t,40]:+.2f} q {O_tg[e,t,12]:+.3f} d {np.linalg.norm(O_tg[e,t,7:10]):.3f}")
# systematic: mean qd2 in approach states (dist 0.02-0.06) per environment, and relation to a2 history
print("mean qd2 train %.4f target %.4f ; mean |qd2| train %.4f target %.4f"%(Otr_a[(dtr_a>0.02)&(dtr_a<0.06)][:,33].mean(),Os[:,33].mean(),np.abs(Otr_a[(dtr_a>0.02)&(dtr_a<0.06)][:,33]).mean(),np.abs(Os[:,33]).mean()))
```