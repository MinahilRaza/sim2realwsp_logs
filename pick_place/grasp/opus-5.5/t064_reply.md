HYPOTHESIS: The target gripper's ramp is about 3x slower, which breaks the grasp in two ways. Slowly closing fingers read as nearly stopped, so the arm lifts early. Brief negative gripper commands during closing also stall the slow fingers part-way, whereas in training the fast ramp let the fingers coast through them.

The last run failed with an out-of-memory error, not a logic error. Each `tr['obs'][e,t]` access re-reads the whole array from the .npz file. Old globals from earlier runs (Jacobians, forward-pass outputs) are probably also holding memory. I will check the largest globals, delete the large ones I no longer need, cache the observation arrays once, and rerun the same a7 closing-window analysis.

That analysis compares the fraction of negative a7 in the closing window across training (original weights), target (original) and target (Fix A), plus an attribution of negative blips under Fix A. If the target has many more blips than training and Fix A only partly removes them, finger stall is a separate mechanism worth targeting.

```python
import gc, sys
big=[(k, (v.nbytes if isinstance(v,np.ndarray) else 0)) for k,v in list(globals().items()) if isinstance(v,np.ndarray)]
big=sorted(big,key=lambda x:-x[1])[:15]; print([(k,round(b/1e6,1)) for k,b in big])
for k,b in big:
    if b>5e6 and k not in ('tr','tg'): del globals()[k]
gc.collect()
TRO=np.array(tr['obs']); TGO=np.array(tg['obs']); TRA=np.array(tr['actions']); TGA=np.array(tg['actions'])
TRP=np.array(tr['phases']); TGP=np.array(tg['phases'])
print('cached', TRO.shape, TGO.shape)
```