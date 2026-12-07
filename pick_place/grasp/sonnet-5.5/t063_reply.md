HYPOTHESIS: The target gripper's command slews about 3x more slowly, so closing lasts 14+ steps. The policy's hand keeps moving during that window, mainly by starting the carry (+z/+y) early. Whether the hand drifts along the finger axis or along the approach axis decides if the carton is caught or tipped.

The grasp-onset offsets identify the gripper frame. The carton centre sits within ±0.6 cm along gripper-y at contact, so gripper-y is the finger-closing axis, and it sits 4.4 cm along gripper-z, the approach axis. In training the hand drifts only 0.8 cm along the finger axis while closing. In the target, the original policy already drifts 2.4 cm along it. E1 (k = 3) reverses the mean finger-axis drift from −1.4 to +2.2 cm but does not reduce its size (3.2 cm). So restoring the brake alone does not make the hand hold still along the dangerous axis. Before choosing between "wait" (brake) and "anticipate" (earlier close), I need to know which drift direction actually kills target grasps. For every target closing window I will compute the actual hand drift in the gripper frame at +8 and +14 steps. Alongside it I record whether a two-pad grasp formed within 25 steps, the maximum carton tilt, and the carton displacement. If failures align with approach-axis lift (−z in gripper frame, i.e. pulling up) rather than with finger-axis drift, a brake that suppresses lift (E1) is the right fix despite its sideways drift.

```python
print('seed succ | gripper-frame hand drift +8 / +14 (x, y=finger, z=approach) cm | grasp<=25 | maxtilt | carton disp cm')
for i in range(20):
    t0=first_close(tg,i)
    if t0 is None: continue
    o=tg['obs'][i]; R=quat2mat(o[t0,52:56])
    d8=R.T@(o[t0+8,49:52]-o[t0,49:52])*100; d14=R.T@(o[t0+14,49:52]-o[t0,49:52])*100
    gr=tg['phases'][i,t0:t0+26,1].any()
    x,y,z,w=o[t0:t0+26,10:14].T; tilt=np.degrees(np.arccos(np.clip(1-2*(x*x+y*y),-1,1))).max()
    cd=np.linalg.norm(o[t0+25,7:9]-o[t0,7:9])*100
    print(f" s{tg['seed'][i]:2d} {int(tg['success'][i])} | {np.round(d8,1)} / {np.round(d14,1)} | {int(gr)} | {tilt:4.0f} | {cd:.1f} | gap@t0 {o[t0,60]-o[t0,61]:.3f}")
```