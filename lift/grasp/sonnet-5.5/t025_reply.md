HYPOTHESIS: the hold-phase 10 Hz bang-bang chatter in the arm actions (a feedback limit cycle through joint_acc and joint_vel) vibrates the cube in the pads and drives its creep and ejection; the heavier target cube creeps about 1.6 times faster under the same chatter and so drops more often.

Drops are preceded by a steady creep along the pad width (g2c x drifting to -27 to -30 mm), a shrinking gap and tilt, and the vertical creep is 0.52 mm per 100 steps in training versus 0.83 in the target. Static friction would give no creep at all, so the creep must be vibration-driven. This is testable across the 100 training episodes: if the chatter amplitude differs between episodes, then creep (z, x drift) and later drops should rise with it. I'll compute per-episode chatter (rms of consecutive action changes on arm joints) in the early hold phase, then correlate it with the creep rates and with whether a drop occurs later.

```python
def ep_metrics(d, e, t0=140, t1=240):
    o=d['obs'][e]; a=d['actions'][e]
    if d['is_success'][e,t0:t1].mean()<0.99: return None
    da = np.diff(a[t0:t1,:7],axis=0)
    chat = np.sqrt((da**2).mean())            # rms step-to-step change, arm
    chat_j = np.sqrt((da**2).mean(0))
    amp = a[t0:t1,:7].std(0).mean()
    acc_sd = o[t0:t1,38:45].std(0).mean()
    zdrift = (o[t1,9]-o[t0,9])*1000/(t1-t0)*100
    xdrift = (o[t1,7]-o[t0,7])*1000/(t1-t0)*100
    gapdrift = ((o[t1,56]-o[t1,57])-(o[t0,56]-o[t0,57]))*1000/(t1-t0)*100
    s = d['is_success'][e].astype(int); drop = int(((s[t1:-1]==1)&(s[t1+1:]==0)).sum()>0)
    return dict(ep=e, chat=chat, amp=amp, acc_sd=acc_sd, zdrift=zdrift, xdrift=xdrift, gapdrift=gapdrift, drop_after=drop, gz=o[t0,9], gx=o[t0,7], tilt=tilt_deg(o[t0,3:7]))
M_tr = pd.DataFrame([m for m in (ep_metrics(tr,e) for e in range(100)) if m])
M_tg = pd.DataFrame([m for m in (ep_metrics(tg,e) for e in range(20)) if m])
print(len(M_tr), len(M_tg))
print(M_tr[['chat','amp','acc_sd','zdrift','xdrift','gapdrift','drop_after']].describe().round(3).loc[['mean','std','min','50%','max']])
print('corr (train) chat vs zdrift %.2f, vs |xdrift| %.2f, vs gapdrift %.2f, vs drop %.2f'%(
    np.corrcoef(M_tr.chat,M_tr.zdrift)[0,1], np.corrcoef(M_tr.chat,np.abs(M_tr.xdrift))[0,1], np.corrcoef(M_tr.chat,M_tr.gapdrift)[0,1], np.corrcoef(M_tr.chat,M_tr.drop_after)[0,1]))
print('corr acc_sd vs zdrift %.2f ; amp vs zdrift %.2f'%(np.corrcoef(M_tr.acc_sd,M_tr.zdrift)[0,1], np.corrcoef(M_tr.amp,M_tr.zdrift)[0,1]))
M_tr['chat_q']=pd.qcut(M_tr.chat,4,labels=False)
print(M_tr.groupby('chat_q')[['chat','zdrift','xdrift','gapdrift','drop_after']].mean().round(3))
print('target: chat mean %.3f zdrift %.3f drop_after %.2f'%(M_tg.chat.mean(), M_tg.zdrift.mean(), M_tg.drop_after.mean()), ' train: %.3f %.3f %.2f'%(M_tr.chat.mean(), M_tr.zdrift.mean(), M_tr.drop_after.mean()))
```