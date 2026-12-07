HYPOTHESIS: The target pot is larger (handles 2.8 cm higher and 1.4 cm further out). The policy's reach does not fully follow the moved handles: robot0 ends ~2 cm too low and both grippers end ~2–3 cm too far inward along the handle axis. Grasps fail, mostly for robot0.

The time course shows the policy does not servo onto the new handle location. In training, robot0's grip site settles at about (0.7, −1.3, 0.1) cm from its handle. In target it settles at (0.1, −3.7, −1.8) cm: about 2.4 cm too far toward the pot and 2 cm too low. Robot1 is also ~1.7 cm too far inward in y, but its height is close. Before deciding how to intervene, I need to know which inputs the reach depends on. I also need to check whether the pot gets pushed, since a bigger body may collide with the fingers. Next I'll print per-episode trajectories for a few failed and successful target episodes: pot displacement, grip-site offsets, finger openings, gripper commands and contacts.

```python
ph = tg['phases']; phn = list(tg['phase_names'])
def summ(O, A, P, e, steps=(0,20,30,40,50,60,80,120,200,300,499)):
    for s in steps:
        o=O[e,s]
        print(f"  s{s:3d} pot {(o[0:3]*100).round(1)} q{o[3:7].round(2)} g2h0 {(o[13:16]*100).round(1)} g2h1 {(o[16:19]*100).round(1)} grip0 {(o[65:67]*100).round(2)} grip1 {(o[115:117]*100).round(2)} a7 {A[e,s,7]:.2f} a15 {A[e,s,15]:.2f} ph {P[e,s].astype(int)}")
for e in [0, 7, 9, 3, 13]:
    print('TARGET seed', tseeds[e], 'success', tg['success'][e])
    summ(To, Ta, ph, e)
    print('TRAIN seed', tseeds[e])
    summ(Ro, Ra, tr['phases'][idx], e, steps=(30,40,60,120))
```