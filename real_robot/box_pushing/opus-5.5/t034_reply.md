HYPOTHESIS: Besides the velocity cap and lag, the arm may reach different poses in the target than in training for the same commands (sh1 and el0 tracking offsets differ). The forearm then sits in a different place, and the robot pushes the box with the wrist or gripper end instead of the forearm, for example in target 0, where the box moved 0.34 m before any forearm contact.

In target 0, between t = 4.2 s and 8.2 s, the robot walks forward and the box travels 0.34 m with it. Meanwhile the base clearance stays about 0.42 m and the forearm midpoint stays about 0.2 m outside the box footprint. So some other part of the arm, probably the wrist or gripper end, is pushing the box. The arm is commanded to its saturation pose (sh0 +0.6, sh1 +0.6, el0 -0.8, el1 -0.8, wr0 +0.6 rad), but sh1 reaches only +0.41. Earlier lag-adjusted offsets (q minus commanded target) also differed: sh1 -0.07 in training vs -0.17 in target, el0 -0.83 vs -0.09. So I will compare, joint by joint, how the measured arm position relates to the policy's commanded target in both environments. I will bin the commanded relative target, using clip(a)·scale with a ~0.3 s lag, and show the median reached arm_q_rel per bin. If the target reaches systematically different joint angles for the same command (e.g. sh1 or el0), the arm geometry differs and the forearm-contact strategy breaks. If they match, the end-contact pushing comes from the base motion distortion.

```python
scale=np.array([0.6,0.6,0.8,0.8,0.6]); LAG=15
def arm_pairs(D,E):
    cmd=[];q=[]
    for k in range(E):
        n=int(D['length'][k]); a=np.clip(D['actions'][k,:n,3:8],-1,1)*scale; qq=D['obs'][k,:n,9:14]
        cmd.append(a[:-LAG]); q.append(qq[LAG:])
    return np.concatenate(cmd), np.concatenate(q)
ctr,qtr=arm_pairs(tr,100); ctg,qtg=arm_pairs(tg,16)
names_j=['sh0','sh1','el0','el1','wr0']
for j in range(5):
    bins=np.linspace(-scale[j],scale[j],9)
    out=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        hi2 = hi+1e-6
        mtr=(ctr[:,j]>=lo)&(ctr[:,j]<hi2); mtg=(ctg[:,j]>=lo)&(ctg[:,j]<hi2)
        out.append('[%+.2f,%+.2f] tr %s (n=%d) tg %s (n=%d)'%(lo,hi, np.round(np.median(qtr[mtr,j]),2) if mtr.sum()>20 else '  -  ', mtr.sum(), np.round(np.median(qtg[mtg,j]),2) if mtg.sum()>20 else '  -  ', mtg.sum()))
    print(names_j[j]); print('\n'.join(out))
print('arm_q_rel range train', Otr[:,9:14].min(0).round(2), Otr[:,9:14].max(0).round(2))
print('arm_q_rel range target', Otg[:,9:14].min(0).round(2), Otg[:,9:14].max(0).round(2))
```