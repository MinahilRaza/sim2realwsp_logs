HYPOTHESIS: The weaker target fingers are pinned by the lever under the policy's advance push. The policy reads aperture only from finger 2, so it cannot back off, which causes deep jams (0/100 in training, 5/20 in target). The one-sided hold grip reads as "closed" and lowers the pull.

The approach-change table shows what I wanted in the target: clean target approaches change little (mean |Δlat| 0.7-5.3 mm), while deep-jam episodes change a lot (12-35 mm mean). In training the mean change per episode is small (median 1.8 mm), but single-state peaks of 13-23 mm appear in many episodes whose maximum finger-1 lag is about 0. Those peaks must come from the opposite asymmetry: finger 1 more open than finger 2, which happens when the lever has entered the gap and presses finger 1 outward just before the turn. A1 reads that as "more open" and so changes the push there too. This is a side effect in the grasp stage, not in the free approach. Next I will check its sign and size. I will select phase-0 states near the handle where finger 1 is at least 5 mm more open than finger 2, in both environments, and report the mean Δ in lateral and z push, the change in gripper-command sign, and how many episodes this affects. A1 is acceptable if the change mainly strengthens closing (a7 → close) with a modest lateral increase. If it produces large pushes away from the lever (negative lateral, which could lose the lever), A1 needs a restriction to the lagging case.

```python
for nm_, Ob_, ph_ in [('train', Otr, ph_tr), ('target', Otg, ph_tg)]:
    sel_=[]
    for e in range(Ob_.shape[0]):
        for t in range(500):
            if ph_[e,t]==0 and np.linalg.norm(Ob_[e,t,h2e])<0.06 and (Ob_[e,t,60]+Ob_[e,t,61])>0.005: sel_.append((e,t))
    S_=np.array([Ob_[e,t] for e,t in sel_]); a0=act(S_,Wor); a1=act(S_,W_A1)
    c0=cmd_local_batch(S_,a0); c1=cmd_local_batch(S_,a1)
    loc_y=np.array([to_local(Ob_,e,t)[0][1] for e,t in sel_])
    print(f'{nm_}: {len(sel_)} grasp-stage states (f1 >=5mm more open) in {len(set(e for e,_ in sel_))} eps; lever loc_y mean {loc_y.mean():+.3f}')
    print(f'   mean push orig [{c0[:,0].mean():+.1f},{c0[:,1].mean():+.1f},{c0[:,2].mean():+.1f}] -> A1 [{c1[:,0].mean():+.1f},{c1[:,1].mean():+.1f},{c1[:,2].mean():+.1f}];',
          f' dlat 10/50/90%: {np.percentile(c1[:,1]-c0[:,1],[10,50,90]).round(1)}')
    print(f'   a7 close fraction orig {(a0[:,7]>0).mean():.2f} -> A1 {(a1[:,7]>0).mean():.2f}; frac states dlat<-10: {((c1[:,1]-c0[:,1])<-10).mean():.3f}')
```