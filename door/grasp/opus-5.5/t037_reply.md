HYPOTHESIS: The target gripper's fingers are weak (force-limited, about 0.05 m/s). They are displaced asymmetrically by contact, and the policy reads the gripper only through finger 2, so the approach stalls whenever the weak handle-side finger 1 is blocked by the lever (target episodes 5, 7, 9, 16 and probably 14). Reading the handle-side finger (α = 1) brings back the policy's own trained rule: hold back while the clearance on the handle side is closed.

Episode 9 is a related jam. Finger 1 stayed pinned at 0.000 while finger 2 also stalled at -0.022 under a full open command. The hand was blocked 3.4 cm short of the handle along local x, with the policy pushing along -x (about -37 mm) and only weakly in y. With α = 1 the same states give a clear retreat away from the lever (y -38 mm, z +22 mm), which should free finger 1. So all four pinned jams get the relieving command. The one real cost of α = 1 is in holding: target hold-phase arm actions change by 0.21 on average, because the levered-open finger 1 (0.040) now reads as "fully open". I need to see where that change goes. If it is mainly extra pull along the door-opening direction against the 0.4 rad stop, it's harmless. If it is lateral or vertical motion that could slip the handle, it's a risk to weigh against α = 0.5. I'll decompose the hold- and pull-phase commanded hand motion into world x/y/z for the original policy, α = 0.5 and α = 1, in both environments.

```python
for k,n in [(2,'pull'),(3,'hold')]:
    for nm,Ob,ph in [('train',O,ph_tr),('target',Ot,ph_tg)]:
        X=Ob.reshape(-1,64)[ph.reshape(-1)==k]
        rows=[]
        for al in [0,0.5,1.0]:
            Xa=obs_alpha(X,al) if al>0 else X; a=act(Xa); e=(0.05*a[:,:7])@J_pull*1000
            rows.append(f'a{al}: mean[{e[:,0].mean():+.1f},{e[:,1].mean():+.1f},{e[:,2].mean():+.1f}] |e| {np.linalg.norm(e,axis=1).mean():.1f}')
        print(f'{n:4s} {nm:6s}', ' | '.join(rows))
print('pull dir (world)', u_pull.round(2))
```