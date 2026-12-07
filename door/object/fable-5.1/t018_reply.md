HYPOTHESIS: the target handle's restoring spring keeps it from yielding when the hand first presses; the policy, which in training sees the handle angle rise immediately on contact and uses that (plus the open-finger state) as its cue to switch to a hard push, stays in a weak "aligning" mode, the lever then forces the fingers closed, the push weakens further and the hand slides off.

In ep2 at step 50 the finger states are still equal in both environments (0.031 vs 0.032) yet a[3] is already 0.43 in the target vs 1.0 in training; the only salient difference at that moment is that the training handle has started to yield (0.06 rad) while the target handle is still at 0. So the first link in the chain is the handle lag itself, not the fingers; finger closure comes later (steps 58-67) and compounds it. I will attribute the action gap at the early-turn steps (45-62) and measure the direct sensitivity of each output to handle_qpos, handle_to_eef z and gripper_qpos by finite-difference perturbations across many "at-handle" states from both environments, to see the sign and size of these learned dependencies.

```python
base,res=swap_attrib(2, list(range(44,64,2)), 3)
print("a[3] early turn: target", base[:,0].round(2), "train-matched", base[:,1].round(2))
order=np.argsort(-np.abs(res.mean(0))); print([(fields[j], round(res.mean(0)[j],3)) for j in order[:8]])
# finite-difference sensitivities at "at-handle" states: dist<0.04, hinge<0.05
def sens(o, idxs, deltas, outs=(1,2,3,5,7), nmax=3000):
    m=(np.linalg.norm(o[:,:,10:13],axis=2)<0.04)&(o[:,:,6]<0.05); X=o[m][:nmax]
    a0=policy_act(W,X)
    for idx,dl in zip(idxs,deltas):
        X2=X.copy(); X2[:,idx]+=dl; a1=policy_act(W,X2)
        print(f"  obs[{idx}] {[k for k,s in OBS_FIELDS.items() if s.start<=idx<s.stop][0]} +{dl}: mean d action", (a1-a0).mean(0)[list(outs)].round(3), " (outs 1,2,3,5,7)")
print("TRAIN at-handle states:"); sens(o_tr,[13,13,12,11,60,61],[0.2,-0.2,-0.02,-0.02,-0.01,0.01])
print("TARGET at-handle states:"); sens(o_tg,[13,13,12,11,60,61],[0.2,-0.2,-0.02,-0.02,-0.01,0.01])
```