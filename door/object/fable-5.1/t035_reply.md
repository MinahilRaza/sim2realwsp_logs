HYPOTHESIS: the policy uses its free finger (finger 2 = its own gripper target read back through obs 61) as a phase memory; in the target the lagging spring-loaded lever shifts the hand slightly ahead of the lever tip and the gripper set-point toward closed, so this memory drifts into "pull" while the handle is only ~1 rad turned, the push collapses and the handle springs back.

The attribution run was inconsistent: policy_forward's `out` is evidently unclipped while my re-forward clipped, producing a uniform −0.06 artefact per unit. The swap itself is informative (setting finger 2 to the training set-point on target turn states raises a[3] from 0.45 to 0.91) and the finger-2 input spreads over many h0 units (|W0[j,61]| ≈ 0.2-0.3 on the top dozen). I will redo the single-unit attribution with consistent clipping to see whether the finger→push mediation is concentrated in a few first-layer units or distributed.

```python
def fwd_h0(Wd,h0):
    h1=np.tanh(h0@Wd['W1'].T+Wd['b1']); return np.clip(h1@Wd['W2'].T+Wd['b2'],-1,1)
out0=fwd_h0(W,h0); out1=fwd_h0(W,h0o)
contrib=np.zeros((256,8))
for j in range(256):
    h=h0.copy(); h[:,j]=h0o[:,j]; contrib[j]=(fwd_h0(W,h)-out0).mean(0)
for k in [3,5,1,7]:
    order=np.argsort(-np.abs(contrib[:,k]))[:10]
    print(f"a[{k}] total change {out1[:,k].mean()-out0[:,k].mean():+.3f}; sum of single-unit effects {contrib[:,k].sum():+.3f}; top units:", [(int(j), round(contrib[j,k],3)) for j in order])
# cumulative: how many h0 units needed to reach 80% of a[3] effect
o3=np.argsort(-contrib[:,3]); cs=np.cumsum(contrib[o3,3]); print("a[3]: units needed for 50%/80% of positive sum:", np.searchsorted(cs,0.5*cs.max())+1, np.searchsorted(cs,0.8*cs.max())+1, " positive sum", cs.max().round(3))
```