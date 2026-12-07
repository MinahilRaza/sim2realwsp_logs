HYPOTHESIS: The weak target finger 1 gets pinned against the lever, and escapes happen when the lateral push stops so finger 1 can reopen. A second possible weakness is a marginal hold: the door may be held only just above 0.3 rad because the grip is one-sided (finger 1 pushed fully open, finger 2 closed) and the pull effort drops.

The escape traces support the jam mechanism. In ep7, the lateral push fell from +40 to 0 at t88. Finger 1 then reopened from 0 to 36 mm within 12 steps, after which the lever slid into the gap (local y 0.036→0.014) with ordinary push values. In ep16, the escape at t50-56 coincided with the lateral push dropping (+33→+12..+20) and the z push turning from -10 to positive. So relieving lateral push while finger 1 is blocked is the right target. A1 does this strongly only for deep jams. Before choosing between A1 and the gentler mean-aperture variant, I need to know how much the hold phase matters. I will compare final and maximum hinge angles, and the hinge in the last 100 steps, for target versus matched training episodes. If target successes sit only marginally above 0.3 rad, the hold-phase pull effort is a real robustness issue and its correction (A1 raises it) is valuable. If they hold comfortably at about 0.4 rad, hold effects matter only for ep1-like cases.

```python
rows=[]
for e in range(20):
    for nm,Ob in [('tr',Otr),('tg',Otg)]:
        h=Ob[e,:,6]; to=np.argmax(h>0.3) if (h>0.3).any() else -1
        rows.append((e,nm,to,round(h.max(),3),round(h[-100:].min(),3),round(h[-1],3)))
df_h=pd.DataFrame(rows,columns=['ep','env','t_open','max','min_last100','final'])
piv=df_h.pivot(index='ep',columns='env',values=['t_open','max','min_last100','final'])
print(piv.to_string())
print('train eps 0-99 final hinge: mean %.3f, min %.3f, frac<0.32: %.2f' % (Otr[:,-1,6].mean(), Otr[:,-1,6].min(), (Otr[:,-1,6]<0.32).mean()))
```