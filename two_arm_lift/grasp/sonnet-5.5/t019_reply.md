HYPOTHESIS: Robot0's gripper is force-limited in the target environment, so its fingers move at about half the training speed. The policy holds robot0's arm back during closing by reading robot0's finger velocity, so the slower target closing gives too weak an inhibition and the arm lifts before the grasp is made.

Rounding to 3 decimals hid the ratio, and the training closing median was 0 because the filter also caught steps where the fingers had not started moving yet. The rounded numbers already show the pattern: robot0 in the target moves at about 0.002 m/step in both directions, against 0.003-0.004 in training, while robot1 is unchanged. Peak closing velocity also drops: median -0.068 → -0.051 m/s, and the 75th percentile is -0.037 in the target. I will repeat the free-space speed measurement at higher precision, counting only steps where the fingers actually move (more than 0.3 mm/step). The training/target speed ratio for robot0 should be about 1.7-1.9 if the force-limit picture is right, and about 1.0 for robot1 as a control. That ratio will set the scale for the input recalibration.

```python
np.set_printoptions(precision=5, suppress=True)
def free_speed2(d, eps, qi, ai, mode):
    out=[]
    for e in eps:
        O=d['obs'][e]; A=d['actions'][e]
        gap=O[:,qi]-O[:,qi+1]
        for t in range(3,498):
            dg=(gap[t+1]-gap[t])/2
            if mode=='close' and (A[t-3:t+1,ai]>0).all() and gap[t]>0.045 and gap[t+1]>0.04 and -dg>0.0003:
                out.append(-dg)
            if mode=='open' and (A[t-3:t+1,ai]<0).all() and 0.01<gap[t]<0.065 and dg>0.0003:
                out.append(dg)
    out=np.array(out); return np.percentile(out,[50,75,90]).round(5), len(out)
sp={}
for nm,d,eps in [('train',tr,range(100)),('target',tg,range(20))]:
    for r,(qi,ai) in enumerate([(65,7),(115,15)]):
        c=free_speed2(d,eps,qi,ai,'close'); o=free_speed2(d,eps,qi,ai,'open'); sp[(nm,r)]=(c,o)
        print(nm,'robot',r,'close p50/75/90',c[0],c[1],' open',o[0],o[1])
print('ratio train/target robot0 close p75', sp[('train',0)][0][0][1]/sp[('target',0)][0][0][1], ' open p75', sp[('train',0)][1][0][1]/sp[('target',0)][1][0][1])
print('ratio robot1 close p75', sp[('train',1)][0][0][1]/sp[('target',1)][0][0][1], ' open p75', sp[('train',1)][1][0][1]/sp[('target',1)][1][0][1])
```