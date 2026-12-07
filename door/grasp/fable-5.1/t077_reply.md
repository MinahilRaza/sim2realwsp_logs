HYPOTHESIS: in marginal contacts the policy keeps running its approach routine (open fingers) rather than clamping the engaged lever; the target's lower friction makes such marginal contacts and in-grasp lever slides more frequent; hidden unit 148, which switches on when the hand engages the handle and stays on through turn/pull/hold, can carry an added clamping signal to the gripper output.

Unit 148 is ≈0 during the fist approach, ≈0.9 throughout contact in both ep 14 twins (including the sliding segment) and in turn/pull/hold, so it is a candidate carrier for extra closing. Before using it I must know exactly when it switches on relative to the finger-opening window: if it fires before the fingers have opened enough (~0.03 each) a closing term would stop them from admitting the lever. I'll compute per training episode the switch-on time of unit 148 versus the time the fingers reach 0.03 and the contact time, and count how many opening-window steps would change sign under a7 + α·h148 for several α.

```python
rows=[]
for e in range(100):
    h=H1[e,:,148]; g2=-Otr[e,:,61]; g1=Otr[e,:,60]; dd=d[e]
    t_on=int(np.argmax(h>0.5)) if (h>0.5).any() else -1
    t_g=int(np.argmax((g1>0.03)&(g2>0.03))) if ((g1>0.03)&(g2>0.03)).any() else -1
    t_c=int(np.argmax(dd<0.03)) if (dd<0.03).any() else -1
    rows.append((e,t_on,t_g,t_c,dd[t_on] if t_on>=0 else np.nan, g2[t_on] if t_on>=0 else np.nan))
U=pd.DataFrame(rows,columns=['ep','t_on148','t_fingers_open','t_contact','d_at_on','f2_at_on'])
print(U.describe().loc[['mean','std','min','max']].round(3))
print("t_on - t_fingers_open:",(U.t_on148-U.t_fingers_open).describe().round(2).to_dict())
# sign flips in opening window (t in [30, t_fingers_open]) for several alpha
for alpha in [0.3,0.5,0.8,1.0]:
    flips=0; tot=0; closeflips_turn=0; tot_turn=0
    for e in range(100):
        a=Atr[e,:,7]; h=H1[e,:,148]; te=U.t_fingers_open[e]
        if te>30:
            w=slice(30,te); tot+=te-30; flips+=((a[w]<0)&(a[w]+alpha*h[w]>0)).sum()
        mtt=m_turn[e]; tot_turn+=mtt.sum(); closeflips_turn+=((a[mtt]<0)&(a[mtt]+alpha*h[mtt]>0)).sum()
    print(f"alpha {alpha}: opening-window sign flips {flips}/{tot} ({flips/tot:.3f}); turn-phase open->close flips {closeflips_turn}/{tot_turn} ({closeflips_turn/tot_turn:.2f})")
```