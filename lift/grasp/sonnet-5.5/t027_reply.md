HYPOTHESIS: the policy closes the gripper at a roughly fixed time (step 84-90) instead of when the hand has actually reached the grasp pose, so episodes where the hand is still high or off-centre at closing end in marginal grasps; a heavier cube turns those marginal grasps into failures.

Closing happens at step 87 ± 5 regardless of geometry; the hand is still converging in x and z at that moment (z gains another 9 mm and x another 6 mm after the close). Bad training episodes (16 of 100: drop, late lift or failure) close with the hand 9 mm higher on average (z_c = -17.8 vs -8.6 mm). Before building any edit on this, I need to see how sharply the bad-outcome rate depends on z_c, x_c and tilt, and where the failing target episodes lie on those axes.

```python
C['absx']=C.x_c10.abs()
for col,bins in [('z_c',[-50,-20,-12,-6,-2,10]), ('x_c10',[-30,-15,-8,0,8,20])]:
    C['bin']=pd.cut(C[col],bins)
    print(C.groupby('bin',observed=True)['bad'].agg(['mean','count']).round(2).T)
# target eps
rows=[]
for e in range(20):
    o=tg['obs'][e]; tc=first_close(tg['actions'][e,:,7])
    rows.append(dict(ep=e, tc=tc, x_c=o[tc,7]*1000, z_c=o[tc,9]*1000, x_c10=o[tc+10,7]*1000, z_c10=o[tc+10,9]*1000, succ=int(tg['success'][e]), maxz160=o[:160,2].max()))
Ctg=pd.DataFrame(rows).round(1); Ctr20=C.iloc[:20][['tc','x_c','z_c','x_c10','z_c10','bad']].round(1)
print(pd.concat([Ctg.set_index('ep'), Ctr20.add_prefix('tr_')],axis=1).to_string())
# logistic-free summary: bad rate when z_c<-15 or |x_c10|>12
C['marg']=(C.z_c<-15)|(C.x_c10.abs()>12)
print('train marginal-grasp fraction %.2f ; bad rate marginal %.2f vs non-marginal %.2f'%(C.marg.mean(), C[C.marg].bad.mean(), C[~C.marg].bad.mean()))
```