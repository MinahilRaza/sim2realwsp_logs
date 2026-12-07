All the early divergences (episodes 0, 3, 5, 7, 8, 17, 18, 19) happen with the grip site about 0.11 m from the handle centre. There the training run touches the handle or lever, so the handle moves and the arm stalls, while the target arm slides on without touching it. The later divergences (episodes 1, 2, 4, 10, 12 and others) occur at 0.015-0.045 m, when the gripper is already at the handle. This looks like a contact geometry or compliance difference near the handle. It is not a difference in free-motion dynamics. Next I'll characterise the failure modes: for each target episode, the peak and final handle angle, hinge, distance and finger opening, with the training failures for comparison.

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
df_tr_rows=[]
for e in fail_tr:
    h=O_tr[e,:,13]; hg=O_tr[e,:,6]
    print(e, 'hmax %.2f hfin %.2f hgmax %.3f hgfin %.3f dfin %.3f gfin %.3f'%(h.max(),h[-1],hg.max(),hg[-1],np.linalg.norm(O_tr[e,-1,10:13]),O_tr[e,-1,60]))
# train: time distribution for handle>0.5 and door open
t_h = [(O_tr[e,:,13]>0.5).argmax() for e in range(100) if tr['success'][e]]
t_open=[(O_tr[e,:,6]>0.3).argmax() for e in range(100) if tr['success'][e]]
print('train t(h>0.5): mean %.0f sd %.0f ; t_open mean %.0f sd %.0f'%(np.mean(t_h),np.std(t_h),np.mean(t_open),np.std(t_open)))
```