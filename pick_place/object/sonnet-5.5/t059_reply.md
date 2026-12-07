HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. The saved carton-top-referenced gate fixes this by holding the gripper open until the hand is 2 cm below the top while the carton is in the start bin.

The saved weights reproduce G2 exactly, all six tensors are saved, and a copy is in /work/best_1. The remaining weakness is collateral arm change: mean |Δa| of 0.022, p99 about 0.31, in the target pre-grasp and held phases. Most of it comes from giving up two layer-0 units (88 and 222).

The carton-y condition might be readable from an existing layer-0 unit that already separates "carton in start bin" from "carton in target bin". Then only unit 88 would be repurposed and the collateral would roughly halve, while the network's own feature supplies the second condition. I will rank layer-0 units by how cleanly they separate states with carton y < −0.05 from those with y > 0.05: mean difference over summed standard deviations, with saturation noted. A unit with separation well above 3 would be a usable substitute for unit 222.

```python
yv = allX[:,O['milk_pos'].start+1]
A_ = yv<-0.05; B_ = yv>0.05
mA, mB = h0_[A_].mean(0), h0_[B_].mean(0); sA, sB = h0_[A_].std(0), h0_[B_].std(0)
sep = np.abs(mA-mB)/(sA+sB+1e-9)
o_ = np.argsort(-sep)[:10]
for j in o_:
    print(j, 'sep', sep[j].round(2), 'start-bin mean/std', mA[j].round(3), sA[j].round(3), ' out-of-bin mean/std', mB[j].round(3), sB[j].round(3),
          ' start-bin min/max', h0_[A_,j].min().round(3), h0_[A_,j].max().round(3), ' out min/max', h0_[B_,j].min().round(3), h0_[B_,j].max().round(3))
```