HYPOTHESIS: robot0's gripper in the target moves at about 0.55x its training speed. Moving closes take 0.0039 m/step against about 0.0070, and opens 0.0040 against 0.0073, while robot1 is unchanged. The network brakes robot0's lift in proportion to the perceived finger speed, so the slower fingers send a weaker "still closing, wait" signal and the lift starts before robot0's grasp is secure.

Two results support this. The moving-close speed of robot0 is 0.55-0.57x training, the same ratio as for opening. The sweep shows robot0's lift drive falling steadily with perceived closing speed: +0.000124 at v = 0, -0.000029 at v = 0.039 (target speed), -0.000114 at v = 0.06 (training speed). So in the target the network brakes less while robot0 closes. Robot1's lift and a[7] hardly respond to robot0's finger speed. Before I commit to the "rescale robot0's velocity reading" fix, I want to understand the late drops (seed 56 at step 290, seeds 72 and 79), where the policy itself opened both grippers. That could be a separate mechanism, for example a learned release triggered by slow drift in a poor grasp. I will print step-by-step observations around seed 56's release (steps 280-292): tilt, d0, d1, gaps, finger velocities and commands.

```python
o=tg['obs'][e56]; a=tg['actions'][e56]; ph=tg['phases'][e56]
x_,y_,zq,w_ = o[:,3:7].T; tilt=np.degrees(np.arccos(np.clip(1-2*(x_**2+y_**2),-1,1)))
rows=[]
for t in range(276,296):
    rows.append(dict(t=t,a7=a[t,7],a15=a[t,15],g0=o[t,65]-o[t,66],v0=o[t,67],g1=o[t,115]-o[t,116],v1=o[t,117],gr0=ph[t,2],gr1=ph[t,3],z=o[t,2]-0.87,tilt=tilt[t],
                     d0=np.linalg.norm(o[t,13:16]),d1=np.linalg.norm(o[t,16:19]), eef0z=o[t,56], eef1z=o[t,106], h0z=o[t,9], h1z=o[t,12]))
print(pd.DataFrame(rows).round(4).to_string())
print('clip_obs', NORM['clip_obs'])
```