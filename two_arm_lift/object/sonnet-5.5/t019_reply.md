HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy's phase-driven descent brings the open fingers to bar height before lateral alignment, so the outer finger lands on top of the raised bar. The lower pot bottom also shrinks the lift margin.

The surrogate drifts too fast to be useful: 1.7 mm median error at step 5 and about 1-2 cm by step 15, although the one-step joint model has residuals of about 10 µrad. Either one of the reconstructed observation fields differs from the recording (gripper state, acceleration, quaternion sign, velocity) or the policy is very sensitive to it. I'll compare the reconstructed observation after 1, 2 and 3 steps with the recorded one, field by field, in normalised units, and compare the resulting actions. The field with the largest normalised error is the one to fix. If no field is off, the drift comes from closed-loop amplification and I'll have to rely on short horizons.

```python
OO=O_tr[[idx[int(s)] for s in seeds_tg]]; AA=A_tr[[idx[int(s)] for s in seeds_tg]]
Osim,Asim=surrogate_rollout(W, OO[:,0], T=4)
for t in (1,2,3):
    d=(Osim[t]-OO[:,t])/sd
    worst=sorted([(np.abs(d[:,sl]).max(),k) for k,sl in OBS_FIELDS.items()],reverse=True)[:6]
    print('t',t,[(k,round(float(v),3)) for v,k in worst])
    print('   action err max', np.abs(Asim[t]-AA[:,t]).max().round(3), 'action err (recorded obs) ', np.abs(policy_act(W,OO[:,t])-AA[:,t]).max().round(4))
```