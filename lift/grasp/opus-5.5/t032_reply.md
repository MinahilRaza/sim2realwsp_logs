HYPOTHESIS: The target cube is about 3× heavier. The policy's lift/hold commands carry payload compensation sized for the light cube, so marginal lifts stall and holds sag; heavier cubes also rotate out of off-centre grasps more often, which exposes the policy's fragile drop-recovery.

Fix A (feed-forward of the missing payload compensation on j1/j3/j5, gated by the "gripper closed" unit 191) does what it should offline. In held states the vertical command rises by +1.63-1.65 mm/step in both datasets, 96-97% of the ideal 1.70 despite clipping. Reach and open-gripper phases change by only 0.2-0.36 mm/step, against typical reach commands of ~12 mm/step. The gripper output is untouched. One check on the closing phase: the free-motion dynamics fit (Δq = 0.0025·a + 0.68·Δq_prev) means a sustained Δa moves the joints only 0.0078·Δa per step, so the ff raises the grasp point by ≲1 mm over a ~6-step closure, which is negligible. To judge how much Fix A can help and what else is needed, I now want the base failure modes. I will classify all 9 training failures and the 3 target failures by final state: never grasped, dropped and empty gripper closed, held but low, or stuck pressing. If the target failures are the same types as training failures, just more frequent, the fixes should target those mechanisms (stall vs drop-recovery).

```python
def classify(O,A,i):
    cz=O[i,:,2]; w=O[i,:,56]-O[i,:,57]; d=np.linalg.norm(O[i,:,7:10],axis=1)
    lifted=(cz>0.84).any(); fin_w=w[-1]; fin_d=d[-1]; fin_cz=cz[-1]
    if fin_cz>0.84: return 'success'
    if fin_w<0.01: kind='closed EMPTY'
    elif fin_w>0.07: kind='open'
    else: kind='closed ON cube?'
    return f"{kind:16s} lifted_ever={lifted} fin cz {fin_cz:.3f} d {fin_d:.3f} w {fin_w:.4f} last-100 mean a7 {A[i,-100:,7].mean():+.2f} ez {O[i,-1,47]:.3f}"
print('TRAIN failures')
for i in range(100):
    if not tr['success'][i]: print(i, classify(Otr,Atr,i))
print('TARGET failures')
for i in range(20):
    if not tg['success'][i]: print(i, classify(Otg,Atg,i))
```