HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy's descent is an open-loop drive that saturates the shoulder joint (joint 1 clipped in about 90% of approach steps), while lateral alignment is feedback-driven. The open gripper therefore reaches bar/rim height early and misaligned and lands on the bar.

The Cartesian "up" direction is consistent between approach and lift (cosine ≥ 0.9) and is carried mostly by joints 1 and 5. But joint 1's action is clipped at the limit in 87-91% of approach states, and joint 5 in 25-57%. So a modest output bias would mostly be absorbed by the clip. The real descent rate is set by saturation, not by the size of the network output. To design any vertical edit I need to know how far beyond ±1 the pre-clip outputs sit for these joints, in approach, target stall, lift and hold states. If joint 1 sits at about +2-4 pre-clip, only a large shift (or rescaling of that output row) would change the descent. If it sits just above 1, a small bias works.

```python
def preclip(Wd, obs):
    x,p0,h0,p1,h1,out=policy_forward(Wd,obs); return np.asarray(out)
for nm,SS in [('approach',Sa),('target stall',Ss),('lift',Sl),('hold',Sh)]:
    o=preclip(Wt,SS)
    print(nm)
    for r in (0,1):
        rows=list(range(0,7)) if r==0 else list(range(8,15))
        qs=np.percentile(o[:,rows],[10,50,90],axis=0)
        print('  r',r,'p10',qs[0].round(2),'\n      p50',qs[1].round(2),'\n      p90',qs[2].round(2))
```