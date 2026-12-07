HYPOTHESIS: The target handle resists turning and its reaction pushes the eef off the lever; the policy's push is additionally gated by a spurious finger-opening cue, so as the fingers close in the target the push drops, which speeds the slide-off and stall below the latch-release angle.

The distance-binned table pins down the a7 mechanism: in training the fingers are opened by a strong negative a7 at 3–6 cm from the handle (p(a7>0)=0.08–0.27), and at <3 cm (in contact, fingers held open by the lever) a7 is neutral; in the target the eef lingers at 3–6 cm because it is off-centre, and there the network outputs the neutral "in-contact" a7 (+0.06…+0.09), so the fingers slowly close. Units 56, 114, 51, 21 are ≈−1 at d>8 cm and +0.3…+0.9 near the handle in both envs — a clean carrier for a near-handle "open" command. Before building it, I check in the target data whether a stronger push actually reduces the eef's forward drift (regress the 10-step change of dy on the current push and handle angle), because the finger edit only pays off if restoring the push keeps the eef on the lever; I also compare early-contact geometry of target successes vs failures.

```python
# drift analysis within target turn states: d(dy)/10 steps vs push
rows=[]
for e in range(20):
    ts=np.where(mtg[e])[0]; ts=ts[ts<490]
    for t in ts:
        rows.append([e,t,Otg[e,t,13],Otg[e,t,11],Otg[e,t,12],Otg[e,t+10,11]-Otg[e,t,11],Otg[e,t+10,12]-Otg[e,t,12],push(Atg[e,t:t+10]).mean(),Otg[e,t,60], Otg[e,t+10,13]-Otg[e,t,13]])
D=pd.DataFrame(rows,columns=['e','t','h','dy','dz','ddy','ddz','push','grip','dh'])
D=D[(D.h<1.2)]
for lo,hi in ((0,0.5),(0.5,1.0),(1.0,1.5),(1.5,2.5)):
    m=(D.push>=lo)&(D.push<hi); print(f'push in [{lo},{hi}): n={m.sum():4d}  mean ddy {D.ddy[m].mean()*100:+.2f} cm  ddz {D.ddz[m].mean()*100:+.2f} cm  dh {D.dh[m].mean():+.3f} rad/10steps  grip {D.grip[m].mean():.3f}')
print('corr(push, ddy)= %.2f  corr(push,dh)= %.2f  corr(grip,push)= %.2f'%(D[['push','ddy']].corr().iloc[0,1], D[['push','dh']].corr().iloc[0,1], D[['grip','push']].corr().iloc[0,1]))
# same for training (first 100) for reference
rows=[]
for e in range(100):
    ts=np.where(mtr[e])[0]; ts=ts[ts<490]
    for t in ts: rows.append([Otr[e,t,13],Otr[e,t+10,11]-Otr[e,t,11],Otr[e,t+10,12]-Otr[e,t,12],push(Atr[e,t:t+10]).mean(),Otr[e,t+10,13]-Otr[e,t,13]])
Dt=pd.DataFrame(rows,columns=['h','ddy','ddz','push','dh']); Dt=Dt[Dt.h<1.2]
print('train: mean ddy %+.2f cm ddz %+.2f cm dh %+.3f per 10 steps, push %.2f'%(Dt.ddy.mean()*100,Dt.ddz.mean()*100,Dt.dh.mean(),Dt.push.mean()))
# early contact geometry succ vs fail (first 20 near-phase steps)
print('ep  first-20-near-steps: dx dy dz grip push | success')
for e in range(20):
    ts=np.where(mtg[e])[0][:20]
    print(e, Otg[e,ts,10].mean().round(3), Otg[e,ts,11].mean().round(3), Otg[e,ts,12].mean().round(3), Otg[e,ts,60].mean().round(3), push(Atg[e,ts]).mean().round(2), '|', int(Stg[e]), 'hmax %.2f'%Otg[e,:,13].max())
```