HYPOTHESIS: Robot0's gripper is weaker (force-limited) in the target environment, so its fingers close at about half speed and the lifted pot slowly slips out of robot0's grip while it is commanding close; robot1 and the arms are unchanged.

Across all 100 training episodes there is a single high drop, at seed 68, and it is a robot1 release (a15 negative, robot1's gap opening). In the 20 target episodes there are 4 drops from above 0.2 m:
- 3 are robot0 slips under a positive close command: seeds 72, 73 and 79, with robot0's gap snapping shut by 0.007-0.015 m;
- 1 is a robot1 release (seed 56).

This points to a weaker robot0 grip. The policy cannot squeeze harder, because the gripper only reads the sign of its command. A fix has to come from where and when robot0 grasps, or how the load is shared. Next I will measure the slow slip directly: the drift rate of robot0's handle offset (vertical rel0) while the pot is held, and the offset at the start of the hold, in training and target. A uniformly faster creep in target (also in its successes) would show the weaker grip is generic. A larger starting offset in target would show that grasping later, lower on the handle, also contributes.

```python
def hold_stats(d, eps):
    rows=[]
    for e in eps:
        O=d['obs'][e]; P=d['phases'][e]
        z=O[:,2]-0.8
        held = (z>0.17)
        if held.sum()<20: rows.append(dict(ep=e, n=held.sum())); continue
        t0=np.argmax(held)
        idx=np.where(held)[0]
        # contiguous segment from t0
        seg=[t0]
        for t in range(t0+1,500):
            if held[t]: seg.append(t)
            else: break
        seg=np.array(seg)
        r0z=O[seg,15]; r1z=O[seg,18]
        rows.append(dict(ep=e, n=len(seg), t0=t0, r0z_start=round(r0z[:10].mean(),4), r0z_end=round(r0z[-10:].mean(),4),
                         slip0_per100=round((r0z[-1]-r0z[0])/len(seg)*100,4),
                         r1z_start=round(r1z[:10].mean(),4), slip1_per100=round((r1z[-1]-r1z[0])/len(seg)*100,4),
                         gap0=round(float((O[seg,65]-O[seg,66]).mean()),4), gap1=round(float((O[seg,115]-O[seg,116]).mean()),4),
                         potz=round(z[seg].mean(),3)))
    return pd.DataFrame(rows)
hs_tr = hold_stats(tr, range(100)); hs_tg = hold_stats(tg, range(20)); hs_tg['seed']=seeds
hs_trm = hs_tr.set_index('ep').loc[seeds].reset_index()
print(hs_tg.to_string())
print(hs_trm.to_string())
print('train all medians:\n', hs_tr.median(numeric_only=True))
```