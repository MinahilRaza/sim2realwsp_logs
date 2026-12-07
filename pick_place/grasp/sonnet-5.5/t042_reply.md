HYPOTHESIS: In the target environment the reach-and-grasp stage breaks down: most failures (seeds 0, 3, 9, 10, 14, 18, 21, 22) never get both finger pads on the carton. Possible causes are joint tracking that differs (gains on joints 0, 2, 4, 5 and 6 are higher in target), a gripper that opens and closes differently, or a carton that gets displaced.

The comparison shows two failure modes. In 8 of 10 failures the episode never reaches grasp, although the matched training episodes grasp around step 60–110. In 2 failures (seeds 4 and 17) the policy grasps, lifts and carries but never places. Joint tracking also differs. Per unit of action, joints 0, 2, 4, 5 and 6 move about 30–50% further in target (e.g. joint 6: 0.075 vs 0.050), so the target arm may respond more strongly to the same command. The gripper opening is also smaller in target, both when commanded open (0.031 vs 0.035) and when commanded closed (0.029 vs 0.032). Next I will trace the failure episodes step by step: carton displacement and tilt, the closest approach of the grip site, the gripper command and gripper opening. This should tell me whether the carton gets knocked over or pushed away, or whether the hand overshoots or oscillates. Large carton displacement or tilt before grasp would support "the arm moves too much / knocks the carton". A clean approach that simply never closes would point to a perception or timing problem.

```python
def ep_summary(d, i, tag):
    o = d['obs'][i]; a = d['actions'][i]
    mp = o[:,7:10]; mq = o[:,10:14]; eef = o[:,49:52]; g = o[:,60]-o[:,61]
    dist = np.linalg.norm(mp-eef,axis=1)
    # tilt: angle of carton z-axis from vertical; quat xyzw
    x,y,z,w = mq.T
    upz = 1-2*(x*x+y*y)
    tilt = np.degrees(np.arccos(np.clip(upz,-1,1)))
    disp = np.linalg.norm(mp[:,:2]-mp[0,:2],axis=1)
    jv = np.abs(o[:,35:42]).sum(1)
    out=[]
    for t in [0,40,60,80,100,120,150,200,300,499]:
        out.append(f"t{t}:d{dist[t]:.3f} g{g[t]:.3f} a7{a[t,7]:+.1f} tilt{tilt[t]:.0f} disp{disp[t]:.3f} z{mp[t,2]:.3f} jv{jv[t]:.2f}")
    print(tag, ' | '.join(out))
for s in [0,3,9,10,14,4,17]:
    i = int(np.where(tg['seed']==s)[0][0]); j=int(np.where(tr['seed']==s)[0][0])
    print('=== seed',s)
    ep_summary(tr,j,'TR'); ep_summary(tg,i,'TG')
```