HYPOTHESIS: The target plant's 2-step action delay (plus about 0.7× joint response) leaves the policy's arm loop lightly damped at 1.5–2.5 Hz. Its low-frequency velocity swings shake the grasp and push the gripper output over threshold early, causing high grasps and drops.

Run 52 quantifies the gripper-leak mechanism in the linear model. Low-frequency (<3 Hz) a7 fluctuation power driven by arm velocity/acceleration is 6.2 on the target plant vs 1.8 on the training plant (3.5×). That matches run 40's finding that joint_vel explains 58% of a7 variance during target descent vs 4% in training. Reducing arm output strength to g = 0.8 / 0.7 / 0.6 brings it to 2.1 / 1.3 / 0.8, so g ≈ 0.75 restores roughly training-level fluctuation. Before choosing a value, I want to confirm that the two failures not explained by high grasps (ep 4: no grasp; ep 15: narrow grasp then drop) also involve ringing or contact disturbance rather than something unrelated. I'll print compact time series around their approach and grasp: eef–cube offsets, cube height and tilt, a7, finger position and action saturation. If they show cube pushes or tilts coinciding with saturated, oscillating arm actions, the ringing hypothesis covers all four failures; if not, a separate mechanism needs its own fix.

```python
def show(D,e,t0,t1,step=3):
    o=D['obs'][e]; a=D['actions'][e]
    g2c=o[:,F['gripper_to_cube_pos']]; cube=o[:,F['cube_pos']]; cq=o[:,F['cube_quat']]
    tilt=np.degrees(2*np.arccos(np.clip(np.abs(cq[:,3]),0,1)))  # total rotation angle incl yaw
    # tilt from vertical: angle between cube z-axis and world z
    x,y,z,w=cq.T; zz=1-2*(x**2+y**2); tiltv=np.degrees(np.arccos(np.clip(zz,-1,1)))
    print(f"ep {e}  t | g2c(x,y,z) cm | cube z | tilt | a7 | finger q | max|a| arm")
    for t in range(t0,t1,step):
        print(f"{t:4d} | {100*g2c[t,0]:+5.1f} {100*g2c[t,1]:+5.1f} {100*g2c[t,2]:+5.1f} | {cube[t,2]:.4f} | {tiltv[t]:5.1f} | {a[t,7]:+.2f} | {o[t,F['gripper_qpos']][0]:.4f} | {np.abs(a[t,:7]).max():.2f}")
show(tg,4,80,170,3)
show(tg,15,110,200,3)
```