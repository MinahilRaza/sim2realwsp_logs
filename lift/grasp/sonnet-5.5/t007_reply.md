HYPOTHESIS: in the target environment the held cube sits a few mm lower during the lift (extra load, or a changed grip), and since the policy's lift height has only a few mm of margin over the success threshold z = 0.84, the hard episodes tip into failure.

The extra load on the arm during holding is small (about 0.04 rad/s² on joints 3 and 5), and the policy's mean actions shift to compensate. The cube heights in several successful episodes are 5-10 mm lower in the target. Because the lift only clears the 0.84 m threshold by a few mm to 3 cm, a small sag matters. I'll quantify held-phase cube z, eef z and the cube-gripper offset per matched episode, and how the margin to 0.84 is distributed in the 100 training episodes.

```python
def held_stats(d, E, t0=200):
    out=[]
    for e in range(E):
        m = d['is_success'][e,t0:]
        if m.mean()<0.9: out.append((e,np.nan,np.nan,np.nan,np.nan)); continue
        o = d['obs'][e,t0:]
        out.append((e, o[:,2].mean(), o[:,47].mean(), o[:,9].mean(), (o[:,56]-o[:,57]).mean()))
    return np.array(out)
s_tr = held_stats(tr,20); s_tg = held_stats(tg,20)
print('ep  cubez tr/tg   eefz tr/tg   g2c_z tr/tg   gap tr/tg')
for a,b in zip(s_tr,s_tg):
    print(int(a[0]), a[1].round(4), b[1].round(4), '|', a[2].round(4), b[2].round(4), '|', a[3].round(4), b[3].round(4), '|', a[4].round(4), b[4].round(4))
ok = ~np.isnan(s_tr[:,1]) & ~np.isnan(s_tg[:,1])
print('mean diff cube z (tg-tr)', (s_tg[ok,1]-s_tr[ok,1]).mean().round(4), 'eef z', (s_tg[ok,2]-s_tr[ok,2]).mean().round(4))
# training distribution of held cube z over all 100
sa = held_stats(tr,100); print('train held cube z quantiles', np.nanpercentile(sa[:,1],[0,5,25,50,75,95,100]).round(4))
# eef z at the time of first lift, plus max z reached
for e in [6,15,16,0,18,8]:
    print('ep',e,'max cube z tr/tg', O_tr[e,:,2].max().round(3), O_tg[e,:,2].max().round(3), 'max eef z', O_tr[e,:,47].max().round(3), O_tg[e,:,47].max().round(3))
```