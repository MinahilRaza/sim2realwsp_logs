HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. In some episodes the grip site is then above the handle when the fingers finally close, and those episodes mostly fail.

The closure-height model is validated: on the 20 target trajectories, the original policy run through the gripper model reproduces the real closure heights (r = 0.98). The candidate comparison is sobering, though. On training trajectories every anticipation edit increases high closes (>1.2 cm above the handle): best_3 12% versus 3% for the original, F1g 0.5 20%. These early closes come mostly in hover episodes (best_3 21%) but also in 9% of non-hover episodes. Training trajectories cannot show the late failure mode, because there the handle rises with the already-closed gripper. So this metric counts only the cost of anticipation, not its benefit, and on its own it would favour no edit. The benefit has to come from target trajectories. On those, best_3 reduces high closes from 15% to 10%, but "ok" drops from 80% to 65%. I need to see per episode where the edits move closure heights: successes 0-9 must not be pushed out of the ok band, and failures 53/56/65/72/73/79 should move into it. I will print, for each target episode, the real closure height and the modelled heights under each candidate, with the closure time relative to pot rise.

```python
rows=[]
cl_tg = {}
for nm in ['orig','best3','F1g.35','B17.20','F1g.50']:
    Wd=cands_[nm]; gs,_=sim_gripper(Wd, Ot, rg, ag); hz=np.full(20,np.nan); tcl=np.full(20,-1)
    for e in range(20):
        op=np.where(gs[e]>0.07)[0]; c=np.where((gs[e]<0.042)&(np.arange(500)>op[0]))[0] if len(op) else []
        if len(c): hz[e]=Ot[e,c[0],15]; tcl[e]=c[0]
    cl_tg[nm]=(hz,tcl)
trise = np.array([ (np.where(Ot[e,:,2]-Ot[e,0,2]>0.003)[0][0] if (Ot[e,:,2]-Ot[e,0,2]>0.003).any() else -1) for e in range(20)])
print('seed succ | real hz | ' + ' | '.join(f'{nm}: hz, tcl-trise' for nm in cl_tg))
for e in range(20):
    s=f'{seeds_t[e]:3d} {int(succ_t[e])} | {real_tg[e]:+.3f} | '
    s+=' | '.join(f'{cl_tg[nm][0][e]:+.3f} {cl_tg[nm][1][e]-trise[e]:+4d}' for nm in cl_tg)
    print(s)
```