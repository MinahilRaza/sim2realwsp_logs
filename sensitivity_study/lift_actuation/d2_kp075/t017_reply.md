HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) makes the loop through joints 0, 2, 4 and 6 (lateral and yaw/wrist corrections) unstable. The resulting ~9-step limit cycle wobbles the approach, triggers the gripper at random heights and opens it during hold.

The participation analysis separates the joints. Joints 0, 2, 4 and 6 carry 86-90% of the unstable modes in approach and grasp, and joints 1 and 3, the vertical/descent joints, carry almost nothing (0-6%). This explains the ±10 mm y wobble, since joints 0 and 2 move the gripper in y, and joint 5 is minor. The edit can therefore reduce the gain of only the unstable rows and leave the descent/lift rows with their trained momentum, which removes the hover problem of the uniform scaling. I evaluate row-specific gains for rows 0, 2, 4, 6 (and 5) and check spectral radius, path direction, the z-bin gripper/vz table (which should stay close to training), and the hold gripper statistics.

```python
gl=lambda g,g5=1.,g1=1.,g3=1.: [g,g1,g,g3,g,g5,g]
cd={'lat.5':gl(.5),'lat.4':gl(.4),'lat.5 j5 .5':gl(.5,.5),'lat.4 j5 .5':gl(.4,.5),'lat.4 j5.5 13:.8':gl(.4,.5,.8,.8),'lat.4 j5.6 13:.7':gl(.4,.6,.7,.7)}
W2_={c:rows(Wo,gv) for c,gv in cd.items()}
for c,Wc in W2_.items():
    print('%-20s'%c,scan2(Wc))
    print('   path s=.87: ap cos %.3f p10 %.3f |v| %.2f vz %.2f vy %.2f'%cmp_path(Wc,.87,ap),'| gr cos %.3f p10 %.3f |v| %.2f vz %.2f vy %.2f'%cmp_path(Wc,.87,gr))
print('gripper/vz table (vel*.87, target steady state)')
for c,Wc in {'orig':Wo,**W2_}.items(): print('%-20s'%c,table(Wc,.87))
```