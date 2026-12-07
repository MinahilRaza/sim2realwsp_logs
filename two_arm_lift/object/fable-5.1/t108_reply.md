HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

This reveals a weakness of the current float direction: with the gate on, the net (clipped) command moves the hand up (+24/+12 mm/step median) but its horizontal component shifts from −21 mm/step (toward the bar) to +3 (slightly inboard, away from the bar) for arm0 — the shoulder lift carries the hand forward over the pot. The hop cycle would still make net outward progress only during the off-steps, when the hand is back in contact — exactly the wedged condition. A float direction that lifts *and* keeps or adds outward (toward-the-bar) motion would be better. I will look at the per-joint Jacobian columns in the handle frame (mm per unit action) at the stall states for both arms, to find a 2–3-joint combination that gives up + outward under clipping (e.g. shoulder j1 negative with elbow j3 compensation).

```python
def jcols_handle(o, r):
    q=o[19:26] if r==0 else o[69:76]; Bp,yw=BASE[r]; J=jac(q,Bp,yw); Hf=handle_frame(o,r)
    return (Hf@J)*0.05*1000   # mm per unit action (a=1 -> 0.05 rad)
for r in (0,1):
    Js=[]
    for _,rw in dtg.iterrows():
        if rw.t0==0 or int(rw.arm)!=r: continue
        e=int(np.where(tg['seed']==rw.seed)[0][0]); Js.append(jcols_handle(O_tg[e,int(rw.t0)],r))
    Js=np.array(Js); Jm=Js.mean(0); Jsd=Js.std(0)
    print(f'arm{r}: mean J (rows inward/along/up; cols j0..j6), mm per unit action, n={len(Js)}'); print(np.round(Jm,1)); print(' std'); print(np.round(Jsd,1))
```