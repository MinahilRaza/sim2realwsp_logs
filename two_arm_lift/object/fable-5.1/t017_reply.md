HYPOTHESIS: the target pot body is ~20% larger (rim and handles 2.8 cm higher); the policy's approach has an open-loop height plateau (grip site ≈ 2 cm above the small pot's bar, fingertips just clearing its rim) tied to its joint configuration rather than to the handle height, so with the bigger pot the fingertips land on the raised rim/handle loop while the gripper is still inward of the bar, and the weak joint impedance leaves the arm wedged.

In training the gripper also passes over the rim region at inward 40-65 mm, but at a height of +21-26 mm above the bar where the fingertips just clear the rim; in the target the same absolute plateau is ~1 cm too low and the fingertips touch. Since the vertical motion is not driven by g2h_z, I need to know what does drive the final descent onto the bar (contact, g2h, or configuration) — this decides whether a perceived-height shift would stop the final grasp. I will tabulate, for several training episodes, the intended vertical motion and the local gains (vertical response to g2h_z and to inward offset) along the trajectory t=0..60, and specifically near the grasp (inward offset < 2 cm). If the final descent is also open-loop (plateau then drop regardless of g2h_z), a uniform perceived-height shift would break the grasp, and the fix must instead change the arc shape (e.g. descend only after lateral alignment).

```python
def gain_at(o, robot):
    G,b = cart_gain(o, robot); return G, b
for e in [0,3,9]:
    print(f'--- train ep {e} robot0: t, rel(inward,along,up) mm, intended motion mm/step, dUp/dHz, dUp/dInward, dInward/dInward')
    for t in range(0,64,4):
        o=O_tr[e,t]; G,b = gain_at(o,0); R=rel_in_handle_frame(o,0)
        print(f't={t:2d} rel {np.round(R*1000,0)} intend {np.round(b*1000,1)} gUp/hz {G[2,2]:+.2f} gUp/in {G[2,0]:+.2f} gIn/in {G[0,0]:+.2f} grip a {A_tr[e,t,7]:+.2f} fingers {np.round(O_tr[e,t,65:67],3)}')
```