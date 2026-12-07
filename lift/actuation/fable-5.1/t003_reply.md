HYPOTHESIS: the target environment has altered dynamics (slower/weaker joint tracking or a different gripper/cube physics), delaying the lift by ~40 steps and causing drops.

The initial observations are identical, so the environments differ in dynamics, not in initial state or sensing offsets. Lift onset is delayed from ~100 to ~140 steps in every target episode, and several episodes lose the cube later (frac lifted 0.57 vs 0.72) or never lift (ep 4). I now compare the commanded joint deltas (0.05·a) to the realised joint motion in both environments, and compare the gripper finger trajectories, eef z and cube z, in matched episodes, to find which part of the dynamics changed. If joint tracking is identical but the gripper/cube interaction differs, the issue is grasping (friction, cube mass); if joint tracking ratios differ, it is the arm controller.

```python
def track_ratio(d, eps):
    obs = d['obs'][eps]; act = d['actions'][eps]
    jp = obs[:,:,10:17]
    dq = jp[:,1:,:] - jp[:,:-1,:]
    cmd = 0.05*act[:,:-1,:7]
    # per joint regression slope dq ~ k*cmd (steps 0..150)
    out=[]
    for j in range(7):
        x = cmd[:,:150,j].ravel(); y = dq[:,:150,j].ravel()
        out.append((x*y).sum()/((x*x).sum()+1e-12))
    return np.array(out)
print('train tracking slope dq/cmd', track_ratio(tr, slice(0,20)).round(3))
print('target tracking slope dq/cmd', track_ratio(tg, slice(0,20)).round(3))
# compare trajectories ep 0
i=0
for t in [0,20,40,60,80,100,120,140,160,200,300,499]:
    o1=tr['obs'][i,t]; o2=tg['obs'][i,t]
    print(t, 'train eef', o1[45:48].round(3), 'cube z', o1[2].round(3), 'grip', o1[56:58].round(3), 'a7', tr['actions'][i,t,7].round(2),
          '| target eef', o2[45:48].round(3), 'cube z', o2[2].round(3), 'grip', o2[56:58].round(3), 'a7', tg['actions'][i,t,7].round(2))
```