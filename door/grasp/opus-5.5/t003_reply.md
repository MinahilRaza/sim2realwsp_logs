HYPOTHESIS: The target environment differs in dynamics rather than in sensing: step-0 observations are identical, but trajectories diverge afterwards. The failures look like a door that falls back closed (episode 1 reaches 0.3 rad and ends at 0.27), a handle turn that never starts (episode 5) and a handle turn that stops partway (episode 14, 0.91 rad).

Step-0 observations match exactly between matched episodes, so any difference comes from how the world responds to actions, not from the initial state. Successful target episodes still open the door, but often later than in training (for example episode 7 at step 238 versus 171). Episode 1 opens and then drifts back below 0.3 rad. That suggests the door is harder to hold open: a closing spring on the hinge, more hinge damping or friction, or a heavier door. Next I'll find the first step where the observations diverge and which fields change first. I'll also compare the arm's response to actions (joint displacement per action in free motion), which tells arm dynamics apart from door/handle dynamics. If the arm responds the same in free space and the divergence appears only once the gripper touches the handle or the door, the change is in the door mechanism.

```python
def div_report(i):
    d = np.abs(Ot[i]-O[i])
    for k,s in OBS_FIELDS.items():
        dd = d[:,s].max(1)
        t = np.argmax(dd>1e-6) if (dd>1e-6).any() else -1
        print(f'  {k:18s} first diff step {t:4d}  diff@t {dd[t] if t>=0 else 0:.2e}')
for i in [0,2,5]:
    print('ep',i); div_report(i)
# arm response: joint pos change vs action, free motion (first 40 steps)
jp = OBS_FIELDS['joint_pos']
def resp(Ob,Ac,t0,t1):
    dq = Ob[:,t0+1:t1+1,jp]-Ob[:,t0:t1,jp]
    a = Ac[:,t0:t1,:7]
    return dq.reshape(-1,7), a.reshape(-1,7)
for nm,Ob,Ac in [('train',O[:20],A[:20]),('targ',Ot,At)]:
    dq,a = resp(Ob,Ac,0,40)
    print(nm, 'ratio dq/(0.05a) per joint (lstsq slope):', [(np.dot(dq[:,j],a[:,j]*0.05)/np.dot(a[:,j]*0.05,a[:,j]*0.05)).round(3) for j in range(7)])
```