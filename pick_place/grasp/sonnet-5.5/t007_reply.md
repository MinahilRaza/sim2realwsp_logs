HYPOTHESIS: The target gripper closes about 3x more slowly (fingers reach ~0.02 m/s vs ~0.06 m/s, with extra lag at onset). The arm, as in training, starts lifting a few steps after the close command, so in the target the hand leaves before the fingers reach the carton and they close on air.

Seed 9 shows the mechanism. In both environments the policy commands close at step ~58 and the hand descends to eef z ≈ 0.933 at step 70, then rises.
- Training: the fingers stop at a gap of 0.048 m (carton width) by step 76 and the carton rises with the hand.
- Target: the gap is still 0.050 m at step 76 while the hand is already rising and 7 cm from the carton centre. The gap keeps shrinking to 0.006 m (closed on nothing), the policy reopens, and its later regrasp attempts also flicker open and closed before the slow fingers can close.

To pin down the gripper change and to know how long a "close" takes in each environment, I'll measure the step-by-step finger gap after sustained close commands. I'll use unobstructed stretches with gap between 0.05 and 0.075, in both environments. I'll also check whether the gripper responds to command magnitude or only its sign, which decides whether scaling the gripper output could speed it up. Finally I'll check grip holding in the target lifts: does the carton stay with the hand once grasped?

```python
def finger_speed(obs, act):
    gap = obs[:,:,60]-obs[:,:,61]
    res = {}
    # consecutive close commands for k steps
    rows=[]
    for e in range(obs.shape[0]):
        for t in range(3,499):
            if np.all(act[e,t-3:t+1,7]>0.5) and 0.05<gap[e,t]<0.075:
                rows.append((gap[e,t]-gap[e,t+1], act[e,t,7]))
    rows=np.array(rows); return rows
for nm,(o,a) in {'train':(tr['obs'],tr['actions']), 'target':(obs_t,act_t)}.items():
    r=finger_speed(o,a)
    print(nm, 'gap closure per step after >=4 close cmds: n', len(r), 'median', np.median(r[:,0]).round(4), 'p90', np.percentile(r[:,0],90).round(4), 'm/step -> m/s', (np.percentile(r[:,0],90)*20).round(3))
# magnitude dependence: opening from closed-ish under small-negative vs -1 commands, train
for nm,(o,a) in {'train':(tr['obs'],tr['actions']), 'target':(obs_t,act_t)}.items():
    gap = o[:,:,60]-o[:,:,61]; dg = gap[:,1:]-gap[:,:-1]; aa=a[:,:-1,7]; prev=np.concatenate([np.zeros((a.shape[0],1)),a[:,:-2,7]],1)
    m_ok = (gap[:,:-1]>0.02)&(gap[:,:-1]<0.07)
    for lo,hi in [(-1.01,-0.9),(-0.6,-0.1),(0.1,0.6),(0.9,1.01)]:
        m = m_ok&(aa>=lo)&(aa<hi)&(np.sign(prev)==np.sign(aa))
        print(nm, f'a7 in [{lo},{hi}) same sign prev: n={m.sum()} mean dgap {dg[m].mean():+.4f}')
seeds=list(tg['seed'])
e=seeds.index(9)
print('seed 9 target step-by-step 56-96 a7,gap:', [(t, round(float(act_t[e,t,7]),1), round(float(obs_t[e,t,60]-obs_t[e,t,61]),4)) for t in range(56,96,2)])
print('seed 9 train step-by-step 56-80 a7,gap:', [(t, round(float(tr['actions'][9,t,7]),1), round(float(tr['obs'][9,t,60]-tr['obs'][9,t,61]),4)) for t in range(56,80,1)])
```