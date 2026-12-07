HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy's phase-driven descent brings the open fingers to bar height before lateral alignment, so the outer finger lands on top of the raised bar. The lower pot bottom also shrinks the lift margin.

The surrogate drift comes from my reconstruction, not the policy. robot0's eef_quat_site differs by 8.6 sd already at step 1. My continuity rule picks the wrong one of the two equivalent signs for a component with tiny variance, and robot0's gripper velocity is off by about 2 sd. I'll inspect the recorded quat_site values to find the sign convention robosuite uses, for example a fixed sign on one component, and look at the gripper qvel values at the start. With these two fixes the reconstructed observations should match to well under 1 sd, and the action error at step 1 should drop near zero.

```python
for r in (0,1):
    sl=slice(61,65) if r==0 else slice(111,115); sl2=slice(57,61) if r==0 else slice(107,111)
    v=O_tr[:,:100,sl].reshape(-1,4); v2=O_tr[:,:100,sl2].reshape(-1,4)
    print('r',r,'quat_site comp sign fractions (+):',(v>0).mean(0).round(3),'mean',v.mean(0).round(3),'sd',sd[sl].round(3))
    print('    eef_quat sign fractions (+):',(v2>0).mean(0).round(3),'mean',v2.mean(0).round(3),'sd',sd[sl2].round(3))
print('recorded quat_site t0..2 ep0:',O_tr[0,0:3,61:65].round(3),'\nsim:',Osim[0:3,0,61:65].round(3))
print('gripper qvel recorded t0..3', O_tr[0,0:4,67:69].round(4), 'sim', Osim[0:4,0,67:69].round(4))
print('gripper qpos recorded t0..3', O_tr[0,0:4,65:67].round(4), 'sim', Osim[0:4,0,65:67].round(4), 'grip action',A_tr[0,0:4,7].round(2))
```