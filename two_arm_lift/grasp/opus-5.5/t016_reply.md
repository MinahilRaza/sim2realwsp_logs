HYPOTHESIS: the policy's arm sequence is timed for robot0's training-speed gripper (close in about 10 steps). In the target, robot0's fingers move at only about 0.6x speed (close in about 16 steps), while the lift starts at the usual time, about 0-3 steps after robot0's gap drops below 3 cm instead of about 4-5 steps. Grasps get loaded before they are secure.

The timing table confirms the mechanism across episodes. Robot0's close lasts about 15-17 steps in the target against 9-10 in training; lift onset is nearly unchanged in absolute time. In the failures, lift minus robot0-closed is 0-3 steps (and -42 for seed 53, which reopened), against 3-6 in training. The counterfactual from run 14 showed that the network suppresses the lift while robot0's fingers are moving (closing velocity reads as "wait"). The target's slower fingers give a weaker version of that signal. Before choosing a fix, I will measure the finger speed ratio precisely. I will take sustained close and sustained open segments in free air (gap 3-7 cm, command sign constant for at least 3 steps) for both robots in both environments. Then I will sweep robot0's qvel input at grasp-onset states to see how the lift suppression and a[7] scale with perceived closing speed.

```python
def speed_stats(d, nE, robot):
    qi = 65 if robot==0 else 115; ai = 7 if robot==0 else 15
    cl=[]; op=[]
    for e in range(nE):
        o=d['obs'][e]; a=d['actions'][e]; g=o[:,qi]-o[:,qi+1]
        for t in range(4,498):
            s = np.sign(a[t-4:t+1,ai])
            if not (0.03<g[t]<0.07 and 0.03<g[t+1]<0.07): continue
            if np.all(s>0): cl.append(g[t+1]-g[t])
            if np.all(s<0): op.append(g[t+1]-g[t])
    return np.array(cl), np.array(op)
for robot in [0,1]:
    for nm,d,nE in [('train',tr,100),('target',tg,20)]:
        cl,op = speed_stats(d,nE,robot)
        print('robot',robot,nm,'close n',len(cl),'median dgap/step %.5f p25 %.5f p75 %.5f'%(np.median(cl),*np.percentile(cl,[25,75])) if len(cl) else '', '| open n',len(op),'median %.5f'%np.median(op) if len(op) else '')
```