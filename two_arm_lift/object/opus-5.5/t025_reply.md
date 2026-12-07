HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out). The policy's approach descent is open-loop in height, so the open fingertips land on the taller rim, causing jams and no grasp. Separately, the lift/hold height is set by the policy's own arm configuration rather than by the pot, so the taller pot's bottom ends only ~10–12 cm up (marginal). A heavier pot may add to this.

In later phases the network reads height a bit more. In the hold phase, moving the objects +1 cm raises the up-command by +3.4/+3.3 mm/step and moving its own arm +1 cm lowers it by −3.6/−4.1, so the hold is close to translation-equivariant. Translating perception therefore would not change the hold height much either. To see what sets the hold height and whether the target pot is heavier, I'll compare lift time courses (pot centre height after the first double grasp) and the steady upward command and joint-level holding effort (mean shoulder/elbow action) in training vs target successes. A clearly larger holding effort in target at the same height would indicate extra mass. Equal effort would mean only the geometry differs.

```python
for nm, O_, A__, P_, eps_ in [('train', Otr, tr['actions'], Ptr, np.arange(100)), ('target', To, Ta, Ptg, np.arange(20))]:
    rows=[]
    for e in eps_:
        both = np.where(P_[e,:,2] & P_[e,:,3])[0]
        if len(both)==0: continue
        t0 = both[0]
        held = P_[e, :, 4]
        lift_ok = O_[e, -1, 2] > O_[e,0,2] + 0.05
        if not lift_ok: continue
        zs = [O_[e, min(t0+k,499), 2]-O_[e,0,2] for k in [0,10,20,40,80,150]]
        hold = slice(max(t0+100, 200), 500)
        up0 = potframe_cmd(O_[e, hold], A__[e, hold], 0)[:,2].mean(); up1 = potframe_cmd(O_[e, hold], A__[e, hold], 1)[:,2].mean()
        rows.append(zs + [up0*1000, up1*1000, np.abs(A__[e, hold, 1]).mean(), np.abs(A__[e, hold, 9]).mean(), (O_[e,-1,2]-O_[e,0,2])*100])
    rows = np.array(rows)
    print(nm, 'n lifted eps', len(rows))
    print('   pot rise (cm) after first double grasp at +0,10,20,40,80,150 steps (median):', (np.median(rows[:, :6],0)*100).round(1))
    print('   hold: cmd up robot0/robot1 mm (median)', np.median(rows[:,6:8],0).round(1), ' |a1| |a9| shoulder', np.median(rows[:,8:10],0).round(2), ' final rise cm pct', np.percentile(rows[:,10],[10,50,90]).round(1))
```