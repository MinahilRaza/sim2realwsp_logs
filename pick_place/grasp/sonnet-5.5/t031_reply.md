HYPOTHESIS: The target gripper is ~2.5-3x slower and lags each command reversal. The policy often sends the close command only when the hand reaches the bottom (seed 0: open until step 72, then continuously closed), and the lift starts on an arm-momentum schedule ~2-4 steps later. Training fingers close in ~6 steps; target fingers need ~15, so the hand moves away first.

Run 30 shows two patterns.
- Seed 0: identical command sequences in both environments (fully open until d = 0.067, then sustained close). Training fingers reached the carton in 6 steps; the target fingers were still at 0.062 when the hand moved away. That failure is purely timing.
- Seeds 10, 21, 22: the policy pre-shapes with chattering commands, which in the target stalls the gripper at each reversal.

So the gripper must be told to close earlier during the final approach. The question is whether the policy's "intent to close" builds up gradually, which would make an anticipation shift feasible. I'll compute, along the training approaches, the gripper pre-activation with the gap clamped fully open (0.08) and finger velocity zeroed, i.e. the drive to close independent of the regulator feedback. I'll do this from 25 steps before grasp onset to 5 after, and at release and after place for comparison. A steady ramp over the last ~15 steps means a moderate added close drive in approach states would bring the close forward by a predictable number of steps. A sudden jump only at the bottom means it would not.

```python
def a7pre_clamped(O, gapv=0.08):
    Oc=O.copy(); Oc[...,60]=gapv/2; Oc[...,61]=-gapv/2; Oc[...,62:64]=0
    return policy_forward(W, Oc.reshape(-1,64))[5][:,7].reshape(O.shape[:-1])
rel=np.arange(-25,6)
M=[];Mact=[]
for k in range(100):
    g=grasp_on[k]
    if g<30: continue
    M.append(a7pre_clamped(tr['obs'][k,g-25:g+6])); Mact.append(pre_tr[k,g-25:g+6,7])
M=np.array(M); Mact=np.array(Mact)
print('rel step :', rel[::2])
print('clamped open a7_pre mean:', np.round(M.mean(0)[::2],2))
print('clamped open a7_pre p25 :', np.round(np.percentile(M,25,axis=0)[::2],2))
print('actual a7_pre mean      :', np.round(Mact.mean(0)[::2],2))
print('frac clamped >0         :', np.round((M>0).mean(0)[::2],2))
# release: around open step
R=[]
for k in range(100):
    r=release_info(tr['obs'][k],tr['actions'][k],tr['phases'][k])
    if r and r['open']>20 and r['open']<480: R.append(pre_tr[k,r['open']-15:r['open']+6,7])
R=np.array(R); print('release rel -15..+5 actual a7_pre mean:', np.round(R.mean(0)[::2],2))
```