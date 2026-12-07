HYPOTHESIS: The 1.2x larger target pot raises the handle bar and rim by 2.8 cm and moves the bar 1.4 cm outward. The policy's trained descent profile brings the fingers down to the higher bar or rim before the gripper is positioned to straddle the bar, so the fingers land on top.

Run 57 showed my geometric landing metric is miscalibrated. In the model it labels 37-57% of training approaches as "landing", while only 5-10% of recorded training arms got stuck. It also agrees with recorded target outcomes only 40-70% of the time. The constant upward bias only moved it modestly (target "both clean" 0.05 → 0.20 at bias 0.45).

The likely flaw is that I assumed the fingers open radially, across the outer bar. If the policy does not yaw the wrist to follow the pot (rotated ±60°), the finger axis relative to the handle varies by episode. That changes which approach positions collide.

Next I'll measure, from the recorded grip-site orientation, the angle between the finger-opening axis and the pot's radial axis at grasp time and during the approach, in training and target. If it is roughly constant and radial, the metric's geometry is right and needs recalibrating. If it varies widely, the landing criterion must include the relative wrist yaw.

```python
# grip-site frame axes in pot frame, from recorded robotX_eef_quat_site
def site_axes_potframe(D, r):
    o = D['obs']; Rp = quat_to_mat(o[...,3:7]); Rs = quat_to_mat(o[..., 61+50*r:65+50*r])
    Rrel = np.einsum('etji,etjk->etik', Rp, Rs)   # Rp^T Rs : site axes expressed in pot frame
    return Rrel
for nm,D in [('TRAIN',tr),('TARGET',tg)]:
    for r in (0,1):
        Rrel = site_axes_potframe(D, r)
        m = D['phases'][...,2+r]
        A = Rrel[m]          # (n,3,3) columns = site x,y,z axes in pot frame
        print(nm,'robot',r,'at grasp: site x-axis mean', A[:,:,0].mean(0).round(2), 'y-axis', A[:,:,1].mean(0).round(2), 'z-axis', A[:,:,2].mean(0).round(2))
        # which site axis is ~horizontal; angle of site y-axis wrt pot radial (pot y) in the horizontal plane
        ang = np.degrees(np.arctan2(A[:,0,1], A[:,1,1]))   # angle of site y-axis from pot y-axis
        Rt0 = Rrel[:,10]; ang0 = np.degrees(np.arctan2(Rt0[:,0,1], Rt0[:,1,1]))
        print('    site-y angle vs pot radial at grasp: mean %.1f sd %.1f | at t=10 mean %.1f sd %.1f' % (ang.mean(), ang.std(), ang0.mean(), ang0.std()))
```