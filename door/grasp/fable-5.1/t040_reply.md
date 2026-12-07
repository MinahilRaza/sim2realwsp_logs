HYPOTHESIS: in the target the fingers open too slowly relative to the hand's descent, so the door-side pad lands on top of the handle shaft while the policy presses down to turn; the weak actuator cannot slide the pinned pad outward (the strong training gripper does), so the hand wedges until/unless it happens to lift; the fix is to have the fingers open earlier relative to the descent

The release events support this (ep 7: finger 1 opened right after the hand rose 2 cm; ep 5: the hand never rose and stayed wedged). The decisive variable should be how far open finger 1 is when the hand reaches shaft level (hz crossing 0): if the fingers are already wide enough, the shaft enters the gap cleanly. I will compute q0 at the hz=0 crossing (and the steps between open-start and the crossing) for all target and training episodes and compare blocked vs unblocked cases; if blocked episodes have small q0 at the crossing, "open earlier" is the right remedy and the data give the required lead time.

```python
def q_at_level(o):
    hz=o[:,12]; q0=o[:,60]; q1=o[:,61]
    t_o=np.argmax((q1<-0.004)&(np.arange(500)>25))
    # first t>25 where hz>=0.0 (hand at shaft level or below)
    tl=np.argmax((hz>=0.0)&(np.arange(500)>20))
    return t_o, tl, q0[tl], q0[tl+5] if tl+5<500 else np.nan, hz[t_o]
Q_tg=np.array([q_at_level(tg['obs'][e]) for e in range(20)]); Q_tr=np.array([q_at_level(tr['obs'][e]) for e in range(100)])
print('TARGET: ep | t_open_start | t_level(hz>=0) | q0 at level | q0 5 steps later | hz at open start | blocked | succ')
for e in range(20): print(f'{e:2d} | {int(Q_tg[e,0]):3d} | {int(Q_tg[e,1]):3d} | {Q_tg[e,2]:.4f} | {Q_tg[e,3]:.4f} | {Q_tg[e,4]:+.4f} | {"BLOCKED" if blocked_tg[e] else "-":7s} | {int(tg["success"][e])}')
print('TRAIN: q0 at level mean %.4f std %.4f; lead (t_level - t_open) mean %.1f std %.1f'%(Q_tr[:,2].mean(),Q_tr[:,2].std(),(Q_tr[:,1]-Q_tr[:,0]).mean(),(Q_tr[:,1]-Q_tr[:,0]).std()))
print('TRAIN blocked eps: q0 at level', np.round(Q_tr[blocked_tr,2],4), 'lead', (Q_tr[blocked_tr,1]-Q_tr[blocked_tr,0]))
print('TRAIN failures: q0 at level', np.round(Q_tr[fails_tr,2],4))
print('TARGET blocked: q0 at level', np.round(Q_tg[blocked_tg,2],4), ' unblocked:', np.round(Q_tg[~blocked_tg,2],4))
```