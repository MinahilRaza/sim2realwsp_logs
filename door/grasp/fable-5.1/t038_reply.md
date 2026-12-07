HYPOTHESIS: the weak target gripper cannot shove the handle shaft aside, so finger 1 (door-side) blocks whenever the policy opens the fingers with the shaft offset toward that finger (finger-axis offset ≳ +0.6–1 cm, the policy's habitual alignment); the block releases only when the hand happens to recentre the shaft (offset → 0), which the policy does slowly or not at all

Target eps 7 and 16 show the release mechanism directly: finger 1 opens the moment the shaft's finger-axis offset drops from +0.9–1.1 cm to ≈0 (hand moving ~1 cm along the finger axis). Hence a fix that shifts the policy's lateral alignment set point by ~1 cm toward the robot-side finger (so the shaft sits centred or slightly toward finger 2 when the fingers open) should prevent most blocks. I will quantify the finger-axis offset at opening versus blocking in both environments, the natural spread of that offset in each phase (to size the shift), and how the world-y offset hy relates to the finger-axis offset (to implement the shift on the policy's inputs).

```python
def phase_offsets(o):
    q0=o[:,60]; hq=o[:,13]; hinge=o[:,6]
    t15=np.argmax((q0>0.015)&(np.arange(500)>25))
    R=quat_to_R(o[t15,52:56]); yg=(R.T@o[t15,10:13])[1]; hy=o[t15,11]
    # finger-axis offset during turn (0.3<hq<1.3) and pull
    def mean_yg(mask):
        idx=np.where(mask)[0]
        if len(idx)<3: return np.nan
        return np.mean([(quat_to_R(o[t,52:56]).T@o[t,10:13])[1] for t in idx[::3]])
    return yg,hy,mean_yg((hq>0.3)&(hq<1.3)),mean_yg((hq>1.5)&(hinge<0.3))
P_tr=np.array([phase_offsets(tr['obs'][e]) for e in range(100)]); P_tg=np.array([phase_offsets(tg['obs'][e]) for e in range(20)])
blocked_tg=np.array([asym_tg[e].min()<-0.008 for e in range(20)])
print('train yg at opening: mean %.4f std %.4f; hy: mean %.4f std %.4f; corr(yg,hy)=%.2f'%(P_tr[:,0].mean(),P_tr[:,0].std(),P_tr[:,1].mean(),P_tr[:,1].std(),np.corrcoef(P_tr[:,0],P_tr[:,1])[0,1]))
print('train yg during turn: mean %.4f std %.4f ; during pull: mean %.4f std %.4f'%(np.nanmean(P_tr[:,2]),np.nanstd(P_tr[:,2]),np.nanmean(P_tr[:,3]),np.nanstd(P_tr[:,3])))
print('train: yg at opening for failures:', np.round(P_tr[fails_tr,0],4), ' successes with yg<=0.001:', np.sum((P_tr[:,0]<=0.001)&succ), 'of', np.sum(P_tr[:,0]<=0.001))
print('target yg at opening, blocked?:'); 
for e in range(20): print(e, round(P_tg[e,0],4), 'blocked' if blocked_tg[e] else '-', 'succ',int(tg['success'][e]))
print('target blocked mean yg %.4f vs not blocked %.4f'%(P_tg[blocked_tg,0].mean(),P_tg[~blocked_tg,0].mean()))
```