HYPOTHESIS: The target gripper is ~2.5x slower. The policy's grasp-to-lift timing is an internal schedule carried by its own arm momentum (joint velocities): lift starts ~2-8 steps after the close command and barely depends on the finger gap. In the target the fingers are still open when the lift begins.

The field-swap test shows that the step-to-step switch from descending to lifting is carried almost entirely by joint_vel (plus joint_acc). Swapping joint_vel alone from the onset step into the step two earlier flips joint-1 from +1 to -1 in seed 9 and moves the mean training z proxy from -2.0 to +0.7 mm/step. No sensory field flips it, and the gap and finger velocity have little influence. The policy commits to a lift through its own momentum, with weak dependence on whether the fingers have closed. To see what separates target grasps that succeed from those that miss, I'll tabulate every first lift onset in all 20 target episodes and the training episodes. For each I'll record the finger gap at onset, the steps since a sustained close command began, and whether contact (grasp) follows. I'll also check what goes wrong in seeds 4 and 17, which grasped and carried but never placed.

```python
def lift_events(o, a, ph):
    ev=[]
    for t in range(20,480):
        d=np.linalg.norm(o[t,49:52]-o[t,7:10])
        if a[t,1]<-0.5 and np.all(a[t-2:t,1]>0) and d<0.12 and o[t,51]<1.0:
            # last start of continuous close command
            s=t
            while s>0 and a[s-1,7]>0: s-=1
            g_after = np.where(ph[t:t+15,1])[0]
            ev.append(dict(t=t, gap=round(float(o[t,60]-o[t,61]),3), close_since=t-s if a[t,7]>0 else -1, d=round(float(d),3), grasp_within15=(int(g_after[0]) if len(g_after) else -1)))
            
    return ev
print('TARGET')
for i,s in enumerate(seeds):
    ev=lift_events(obs_t[i],act_t[i],tg['phases'][i])
    print(s, int(tg['success'][i]), [(x['t'],x['gap'],x['close_since'],x['grasp_within15']) for x in ev[:4]])
print('TRAIN (first 20 seeds as in target)')
for s in seeds:
    ev=lift_events(tr['obs'][s],tr['actions'][s],tr['phases'][s])
    print(s, int(tr['success'][s]), [(x['t'],x['gap'],x['close_since'],x['grasp_within15']) for x in ev[:4]])
```