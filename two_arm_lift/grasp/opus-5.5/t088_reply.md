HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. This is fatal only in some episodes (grip site pulled off the handle, or an off-centre loaded grasp); in most it costs nothing.

The label check supports the selection-order reading. Train success on seeds 0-79 is 0.875, and the target list (successes 0-9, failures up to seed 79) implies about 70/80 = 0.875 for the original policy in target too. The failure sets differ, though. Train-only failures are 20, 30, 33, 36, 42, 57 and 78; target-only failures are 28, 53, 56, 65, 72, 73 and 79; 11, 14 and 68 fail in both. Real gap at pot rise does not separate target successes from failures: seeds 0, 2 and 6 succeed with gaps of 0.052-0.064, while 53, 56 and 72 fail with 0.061-0.074. So lateness is usually survivable, and the headroom is about 7-9 points. An anticipation edit that causes early, high closes could cancel that gain, since retries rarely recover. I need an empirical estimate of P(fail | closing height), not just my late/early proxies. I will use the recorded real data from both environments. For each episode I find when robot0's fingers first become nearly closed and the grip-site height relative to the handle at that moment, then tabulate grasp0 near that time and final success by height bin. If closes more than about 1.2 cm above the handle fail much more often, early-high closes must be weighted heavily and the amplitude reduced. If the relationship is flat, the current trade-off stands.

```python
dtr = np.load('/data/train_rollouts.npz'); Otr_ = dtr['obs']; Ptr = dtr['phases']; Str = dtr['success']; Ptg = dtg['phases']
def close_events(O, P):
    res=[]
    for e in range(O.shape[0]):
        o=O[e]; g=o[:,65]-o[:,66]; op=np.where(g>0.07)[0]
        if len(op)==0: res.append((e,-1,np.nan,np.nan,False)); continue
        c=np.where((g<0.042)&(np.arange(500)>op[0]))[0]
        if len(c)==0: res.append((e,-1,np.nan,np.nan,False)); continue
        t=c[0]; hz=o[t,15]; dxy=np.linalg.norm(o[t,13:15]); gr=P[e,max(t-3,0):t+6,2].any()
        res.append((e,t,hz,dxy,gr))
    return res
for nm,O,P,S in [('train',Otr_,Ptr,Str),('target',Ot,Ptg,succ_t)]:
    r=close_events(O,P); hz=np.array([x[2] for x in r]); dxy=np.array([x[3] for x in r]); gr=np.array([x[4] for x in r])
    print(nm, 'hz p10/50/90', np.nanpercentile(hz,[10,50,90]).round(3), ' dxy p50/90', np.nanpercentile(dxy,[50,90]).round(3))
    for lo_,hi_ in [(-1,-0.02),(-0.02,-0.012),(-0.012,-0.005),(-0.005,0.005),(0.005,1)]:
        m=(hz>=lo_)&(hz<hi_)
        if m.sum(): print(f'   hz [{lo_:+.3f},{hi_:+.3f}) n={m.sum():3d} grasp0 near close {gr[m].mean():.2f}  final success {S[m].mean():.2f}  seeds {np.where(m)[0].tolist() if m.sum()<=8 else ""}')
```