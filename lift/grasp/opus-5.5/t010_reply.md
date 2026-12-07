HYPOTHESIS: In failed target episodes the policy stops lifting too early (ep 6: eef parked at 0.835 m, cube at 0.824 m) even though actions are not saturated. It may be reading a misleading signal, such as a shifted/biased observation or a slipped cube, rather than lacking strength.

The static-hold filter found nothing because the arm never comes fully to rest (|qvel| > 0.02 always), so that analysis failed. The ep-6 detail matters more: during the failed hold, the mean target actions on the lifting joints are near zero and unsaturated, just like the training twin. So the policy is not trying and failing to lift; it believes it is at its holding height. Before going further into physics, I will check observation consistency in both datasets. This means checking gripper_to_cube_pos against eef_pos − cube_pos, cos/sin against joint_pos, eef_quat vs eef_quat_site, and the gripper qvel vs Δqpos. A broken identity in the target only would reveal a sensor change; all identities holding equally would point back to object physics.

```python
def checks(O):
    g2c = O[...,7:10]; diff1 = g2c - (O[...,45:48]-O[...,0:3]); diff2 = g2c - (O[...,0:3]-O[...,45:48])
    c = np.abs(O[...,17:24]-np.cos(O[...,10:17])).max(); s = np.abs(O[...,24:31]-np.sin(O[...,10:17])).max()
    dq = (O[:,1:,10:17]-O[:,:-1,10:17])*20; vres = np.abs(dq - O[:,1:,31:38]).mean(axis=(0,1))
    dg = (O[:,1:,56:58]-O[:,:-1,56:58])*20; gres = np.abs(dg - O[:,1:,58:60]).mean(axis=(0,1))
    return np.abs(diff1).mean(axis=(0,1)), np.abs(diff2).mean(axis=(0,1)), c, s, vres, gres, np.abs(O[...,48:52]-O[...,52:56]).mean(axis=(0,1))
for nm,O in [('train',Otr[:20]),('target',Otg)]:
    r = checks(O)
    print(nm, 'g2c-(eef-cube)', r[0].round(5), 'g2c-(cube-eef)', r[1].round(5), 'cos', f'{r[2]:.1e}', 'sin', f'{r[3]:.1e}')
    print('   vel vs dq/dt', r[4].round(4), 'gripvel', r[5].round(4), 'quat-site', r[6].round(4))
# per-dim stats of obs differences: means of each obs over all steps
print('obs mean train(20) - target', np.round(Otr[:20].mean((0,1))-Otg.mean((0,1)),4))
```