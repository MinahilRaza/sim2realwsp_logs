HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's grasp is an absolute-height programme whose anticipatory close is timed for the training carton's top, and the network has no pathway that reads carton height, so it closes at or above the shorter carton's tapered top and the grasp pinches, misses or slips.

No hidden unit is unused: every layer-0 unit has activation std ≥ 0.50 and strong outgoing weights (impact ≥ 15.8). Layer 1 has units with tiny output influence (unit 82: total |W2| × std = 0.10, then 190, 24, 188 …). A top-referenced close gate needs one layer-0 unit to compute hand height minus estimated carton top, and one layer-1 unit to route it to the gripper only. So I need the layer-0 unit whose replacement by its mean (folded into b1) disturbs the actions least. I'll run that ablation (exact recomputation of layer 1 and the output on a fixed-seed subsample of 6000 recorded states from both environments) for every layer-0 unit, and do the same for layer-1 units, ranking by mean |Δaction| over arm joints and gripper. A unit with ablation effect well below the natural step-to-step action variability is safe to repurpose.

```python
rng = np.random.default_rng(0)
idx = rng.choice(len(allobs), 6000, replace=False)
Xs_ = allobs[idx]
_,p0s,h0s,p1s,h1s,outs = policy_forward(W, Xs_)
a_s = np.clip(outs,-1,1)
W1_, b1_, W2_, b2_ = W['W1'], W['b1'], W['W2'], W['b2']
m0 = h0.mean(0); m1 = h1.mean(0)
abl0 = np.zeros((256,2))
for u in range(256):
    dpre = np.outer(m0[u]-h0s[:,u], W1_[:,u])
    h1n = np.tanh(p1s + dpre)
    an = np.clip(h1n@W2_.T + b2_, -1, 1)
    abl0[u,0] = np.abs(an[:,:7]-a_s[:,:7]).mean(); abl0[u,1] = np.abs(an[:,7]-a_s[:,7]).mean()
abl1 = np.zeros((256,2))
for v in range(256):
    an = np.clip(outs + np.outer(m1[v]-h1s[:,v], W2_[:,v]), -1, 1)
    abl1[v,0] = np.abs(an[:,:7]-a_s[:,:7]).mean(); abl1[v,1] = np.abs(an[:,7]-a_s[:,7]).mean()
o0 = np.argsort(abl0.sum(1)); o1 = np.argsort(abl1.sum(1))
print('layer0 least-harm ablations (unit, arm |da|, grip |da|):', [(int(u), round(abl0[u,0],4), round(abl0[u,1],4)) for u in o0[:10]])
print('layer0 median harm', np.median(abl0,0).round(4))
print('layer1 least-harm:', [(int(v), round(abl1[v,0],4), round(abl1[v,1],4)) for v in o1[:10]])
print('natural step-to-step |da| arm', np.abs(np.diff(atr[:,:,:7],axis=1)).mean().round(4), 'grip', np.abs(np.diff(atr[:,:,7],axis=1)).mean().round(4))
```