HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out; mass ~unchanged). The policy's feedforward, contact-stopped approach brings the open fingertips onto the handle bars ~2.8 cm "early", before the gripper is over its grasp corner, and the arm jams. The lift also stops at about the training absolute height, leaving the bottom marginal.

The network does carry a clean approach-phase representation. Layer-1 units 210 and 112 (and layer-0 units 73, 134, 52, 236) sit at ±1 during steps 0–15 and switch sign by the grasp/hold phases. Unit 112 is also among the main descent contributors in the approach and flips to a lift contributor in the hold. Since nothing in the trained computation reads object height during the approach, an effective fix has to add a σ-dependent, approach-gated reduction of the descent. If done through units that are otherwise inactive or constant, it leaves the policy exactly unchanged when σ = 0 (training pot). To see whether such capacity exists, I'll look for dead or constant units: units whose activation barely varies over all recorded states in both environments, and units with negligible outgoing weight.

```python
Xall = np.concatenate([Otr.reshape(-1,119)[::7], To.reshape(-1,119)[::2]])
x_, pre0_, h0_, pre1_, h1_, out_ = policy_forward(Wo, Xall)
sd0 = h0_.std(0); sd1 = h1_.std(0)
outw0 = np.abs(Wo['W1']).sum(0)   # outgoing from h0 unit
outw1 = np.abs(Wo['W2']).sum(0)
print('layer0: lowest-std units', [(k, sd0[k].round(4), h0_[:,k].mean().round(3), outw0[k].round(2)) for k in np.argsort(sd0)[:10]])
print('layer1: lowest-std units', [(k, sd1[k].round(4), h1_[:,k].mean().round(3), outw1[k].round(2)) for k in np.argsort(sd1)[:10]])
# effective influence = std * outgoing weight
inf0 = sd0*outw0; inf1 = sd1*outw1
print('layer0 lowest influence', [(k, inf0[k].round(3)) for k in np.argsort(inf0)[:8]], ' median', np.median(inf0).round(2))
print('layer1 lowest influence', [(k, inf1[k].round(3)) for k in np.argsort(inf1)[:8]], ' median', np.median(inf1).round(2))
print('pre0 abs-mean of lowest-std layer0 units', [np.abs(pre0_[:,k]).mean().round(1) for k in np.argsort(sd0)[:10]])
```