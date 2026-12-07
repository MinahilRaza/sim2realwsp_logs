HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's anticipatory close is effectively timed in absolute height for the training carton's top, and the network has no carton-height pathway, so it closes at or above the shorter carton's tapered top and the grasps pinch, miss or slip.

The systematic part of A2's arm residue is small: the mean intended hand-motion bias is ≤0.3 mm/step in every phase, against intended motions of 3-50 mm/step. There is a joint-3 bias of +0.022 during the approach, mostly in directions that barely move the hand, but it could still drift the posture slightly over a long approach. Most of that residue comes from repurposing a second layer-0 unit for the "carton in start bin" condition. If an existing layer-0 unit already separates "carton in start bin" from "carton in the target compartment" cleanly (saturated at opposite values), the layer-1 gate can read it directly and only one unit needs repurposing. I'll scan all layer-0 units for that separation over every recorded state (carton y < -0.05 vs carton y > 0.03), reporting the worst-case activations in each group.

```python
my = allobs[:,O['milk_pos'].start+1]
gs = my < -0.05; gt = my > 0.03
print('n start-bin', gs.sum(), 'n target-side', gt.sum())
res=[]
for j in range(256):
    hs = h0[gs,j]; ht = h0[gt,j]
    # separation: sign-consistent, worst-case
    sep1 = min(hs.min(), -ht.max())   # start high, target low
    sep2 = min(-hs.max(), ht.min())   # start low, target high
    res.append((max(sep1,sep2), j, 'start+' if sep1>sep2 else 'start-', np.percentile(hs,1), np.percentile(hs,99), np.percentile(ht,1), np.percentile(ht,99)))
res.sort(reverse=True)
for r in res[:8]:
    print('unit %d sep %.3f %s | start p1 %.3f p99 %.3f | target p1 %.3f p99 %.3f'%(r[1],r[0],r[2],r[3],r[4],r[5],r[6]))
```