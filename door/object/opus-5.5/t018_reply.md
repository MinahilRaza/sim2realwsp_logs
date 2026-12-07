HYPOTHESIS: Lower friction at the gripper–handle contact in the target makes the fingers slide along or off the 12.7 cm lever while turning it, so the handle stalls around 1 rad and the grip is lost before the pull.

The lever frame works: radius ≈ 0.127 m. In training the grip site sits ~12 cm out along the lever (near the tip) at a tangential offset of −1.1 → +0.5 cm across the turn, ~1 cm from the lever axis. The tangential axis points up at q = 0, i.e. opposite to the tip's turning motion. The run crashed on an empty bin, so I'll fix that and print the target alongside, adding the 1.2+ bin. A target eef that drifts radially toward or beyond the tip (radial > 12.7 cm) or tangentially away from the lever as the angle grows would show the lever slipping out of the hand.

```python
for name,O in [('tr',O_tr[:20]),('tg',O_tg)]:
    acc={lo:[] for lo in [0.0,0.3,0.6,0.9,1.2]}
    for e in range(20):
        r_=eef_in_lever(O,e)
        if r_ is None: continue
        L=r_[0]; d=np.linalg.norm(O[e,:,10:13],axis=1)
        for lo in acc:
            mm=(O[e,:,13]>=lo)&(O[e,:,13]<lo+0.3)&(O[e,:,6]<0.05)
            if mm.sum()>0: acc[lo].append(np.r_[L[mm].mean(0), d[mm].mean(), O[e,mm,60].mean(), A_tr[e,mm,7].mean() if name=='tr' else A_tg[e,mm,7].mean()])
    for lo,v in acc.items():
        if len(v)==0: print(name,lo,'none'); continue
        v=np.array(v); print(name,'hq',lo,'n_ep',len(v),'rad/tang/ax cm',(v[:,:3].mean(0)*100).round(2),'sd',(v[:,:3].std(0)*100).round(2),'d %.3f finger %.4f a7 %.2f'%(v[:,3].mean(),v[:,4].mean(),v[:,5].mean()))
```