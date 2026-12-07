HYPOTHESIS: The target changes contact physics near the handle (lever geometry, friction or compliance), so the first-touch contact differs and the handle turn does not hold until the door opens.

Run 6 showed that the early divergences (episodes 0, 3, 5, 7, 8, 17, 18, 19) all occur with the grip site about 0.11 m from the handle centre. There the training arm touches the lever and stalls, while the target arm slides past without contact. The later divergences happen at 0.015-0.045 m, with the gripper already at the handle. I'll now characterise the failure modes: peak and final handle angle, hinge, distance and finger opening for every target episode, plus the training failures and the training timing distribution. This will show whether the target handle turns but fails to hold, or never turns properly.

```python
def summ(O, E, tag):
    rows=[]
    for e in range(E):
        h=O[e,:,13]; hg=O[e,:,6]; d=np.linalg.norm(O[e,:,10:13],axis=1); g=O[e,:,60]
        rows.append((e, h.max(), int(h.argmax()), h[-1], hg.max(), hg[-1], d[-1], g[-1], (h>0.5).argmax() if (h>0.5).any() else -1))
    df=pd.DataFrame(rows,columns=['ep','hmax','t_hmax','hfin','hgmax','hgfin','dfin','gfin','t_h>0.5'])
    print(tag); print(df.round(3).to_string())
summ(O_tg,20,'TARGET')
fail_tr=[e for e in range(100) if not tr['success'][e]]
print('train failures', fail_tr)
for e in fail_tr:
    h=O_tr[e,:,13]; hg=O_tr[e,:,6]
    print(e, 'hmax %.2f hfin %.2f hgmax %.3f hgfin %.3f dfin %.3f gfin %.3f'%(h.max(),h[-1],hg.max(),hg[-1],np.linalg.norm(O_tr[e,-1,10:13]),O_tr[e,-1,60]))
t_h = [(O_tr[e,:,13]>0.5).argmax() for e in range(100) if tr['success'][e]]
t_open=[(O_tr[e,:,6]>0.3).argmax() for e in range(100) if tr['success'][e]]
print('train t(h>0.5): mean %.0f sd %.0f ; t_open mean %.0f sd %.0f'%(np.mean(t_h),np.std(t_h),np.mean(t_open),np.std(t_open)))
```