HYPOTHESIS: Robot0's gripper is force-limited in the target environment, so its fingers move at about half the training speed. The policy holds robot0's arm back during closing by reading robot0's finger velocity, so the slower target closing gives too weak an inhibition and the arm lifts before the grasp is made.

The velocity sweep is a clear causal result. On 1,235 training states around the grasp, robot0's lift intent depends strongly on its finger-velocity input:
- at the training closing speed (-0.07 m/s) it is about 0 (-0.28 to +0.22 mm/step);
- at the target's capped speed (-0.04) it rises to +0.54 to +1.05;
- with the fingers stopped it is +1.6 to +2.0.

Finger position matters little, and the gripper command is unaffected. Robot1's lift depends only weakly on robot0's finger velocity. So the most physical fix is input recalibration: scale robot0's finger-velocity columns of W0 by the speed ratio between training and target. The policy then reads the target's slow closing as "closing in progress", exactly as it would in training. To choose that ratio from data rather than by eye, I will measure free-space finger speed with no handle contact, for closing and opening, robot0 versus robot1, in both environments.

```python
def free_speed(d, eps, qi, ai, mode):
    out=[]
    for e in eps:
        O=d['obs'][e]; A=d['actions'][e]
        gap=O[:,qi]-O[:,qi+1]
        for t in range(3,498):
            if mode=='close' and (A[t-3:t+1,ai]>0).all() and gap[t]>0.045 and gap[t+1]>0.04:
                out.append(-(gap[t+1]-gap[t])/2)
            if mode=='open' and (A[t-3:t+1,ai]<0).all() and gap[t]<0.065 and gap[t]>0.01:
                out.append((gap[t+1]-gap[t])/2)
    out=np.array(out); return np.percentile(out,[50,75,90]).round(4), len(out)
for nm,d,eps in [('train',tr,range(100)),('target',tg,range(20))]:
    for r,(qi,ai) in enumerate([(65,7),(115,15)]):
        print(nm,'robot',r,'close per-finger m/step (p50,p75,p90)',free_speed(d,eps,qi,ai,'close'),' open',free_speed(d,eps,qi,ai,'open'))
# peak |finger vel| (obs qvel) during first closure in each episode (before grasp0 first)
def peak_close_vel(d, eps, vi, gi):
    pk=[]
    for e in eps:
        g=d['phase_first_step'][e,gi]
        if g>10: pk.append(d['obs'][e,max(0,g-25):g+1,vi].min())
    return np.percentile(pk,[25,50,75]).round(3)
print('peak closing vel robot0 train', peak_close_vel(tr,range(100),67,2),'target',peak_close_vel(tg,range(20),67,2))
print('peak closing vel robot1 train', peak_close_vel(tr,range(100),117,3),'target',peak_close_vel(tg,range(20),117,3))
```