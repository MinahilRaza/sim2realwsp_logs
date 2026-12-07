HYPOTHESIS: The carton is about 3.7 cm shorter. The policy's approach is tuned to the training carton's top: its descent follows proprioception and its close onset follows arm-deceleration and finger-feedback cues, so in about half of target initial states the fingers first close above the shorter carton's top.

Routing the reluctance through the grasp-state units removes the release penalty entirely. With F2 plus gated F1g at δ = 0.3, 0.5 or 0.8, release timing and releases over the compartment equal F2 alone: median −1 step, 2% more than 5 steps early, 90% over the compartment in training and 83% (unchanged) in target. By contrast, the uniform bias at −0.5 dropped training releases over the compartment to 69%. For the input remap, world-z in the gripper frame is not constant (mean [0.32, −0.19, −0.91], sd about 0.13). The milk_to_eef shift will use the mean direction, an error of at most about 2.4 mm on a weakly used input. Only the wrist-rotation (joint-7) cos/sin inputs ever reach the clip value, and their shift is negligible. Now I will choose δ with the first-close surrogate, using the real gated W2/b2 edit, across carton half-heights. I will also run gated F1g alone (no F2) as the second, fundamentally different fix. The best δ should raise target good closes toward 85–90% with an above-top share of 5% or less, keep the never-close rate at zero, and not push closes much later.

```python
def surr_grid(Wc, tf=None, halves=(0.05,0.056,0.062,0.07,0.081)):
    out=[]
    for hh in halves:
        res=surrogate2(Wc,Oo,Oa,5,190,0.80+2*hh,dz_milk=(0.80+hh)-0.8809,tf=tf)
        d=np.where(np.isnan(res[:,1]),-1,res[:,1])
        out.append(f"{(d>=0.015).mean():.2f}/{(d<0).mean():.2f}/{np.mean(np.isnan(res[:,1])):.2f}/{np.nanmedian(res[:,0]):.0f}")
    return out
tfF2=lambda o:remap_h(o,DZH,dzm=DZM)
rows=[]
for lab,Wc,tf in [('BASE',Worig,None),('F2 .037',Worig,tfF2)]+[(f'F2+F1g d={d}',make_F1g(Worig,d),tfF2) for d in [0.3,0.5,0.8,1.0]]+[(f'F1g only d={d}',make_F1g(Worig,d),None) for d in [1.0,1.5,2.0]]:
    rows.append([lab]+surr_grid(Wc,tf))
print(pd.DataFrame(rows,columns=['cand','h/2=.050','h/2=.056','h/2=.062 TARGET','h/2=.070','h/2=.081 TRAIN']).to_string())
print('cells: good(>=1.5cm)/above-top/never-closed/median close step')
```