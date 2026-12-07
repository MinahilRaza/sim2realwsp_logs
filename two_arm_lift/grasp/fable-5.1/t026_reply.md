HYPOTHESIS: The network's lift trigger is mainly a "robot0 fingers have stopped" detector on the finger-velocity input plus arm/time cues; the half-speed target gripper makes slowly closing fingers read as stopped, so robot0 stops descending and lifts before the fingers close on the handle; amplifying the perceived robot0 finger velocity by k=2.5 recalibrates the detector.

Hold-phase slip events are handled acceptably (mean |Δa| 0.24 at those steps, no systematic gripper opening, quiet hold unchanged). The largest side effect is in steps 3-13, while robot0's fingers open fast: the edited policy's robot0 joint-2 (and joint-0) actions change by >0.5 for ~8 steps. I need to judge whether this early arm deviation is within what the policy normally experiences: I compare, at steps 2-10, the edited target actions with the distribution of original actions in training (mean ± std per component) and estimate the resulting joint-angle deviation (0.05 rad × Σ Δa). If the edited values stay inside the training action range and the integrated deviation is comparable to the approach's own variability, the reach (feedback-controlled over ~20 steps) should be unaffected; otherwise I will reduce k or compensate.

```python
A0tr_=act(W,tr['obs'][:,:14].reshape(-1,119)).reshape(100,14,16)
A0tg_=act(W,tg['obs'][:,:14].reshape(-1,119)).reshape(20,14,16); Aktg_=act(Wk,tg['obs'][:,:14].reshape(-1,119)).reshape(20,14,16)
Aktr_=act(Wk,tr['obs'][:,:14].reshape(-1,119)).reshape(100,14,16)
print('robot0 joints 0,2,4 at steps 1..13: train orig mean(std) | target orig mean | target edited mean | train edited mean')
for t in range(1,14):
    s_=[]
    for c_ in [0,2,4]:
        s_.append(f'j{c_}: {A0tr_[:,t,c_].mean():5.2f}({A0tr_[:,t,c_].std():.2f}) {A0tg_[:,t,c_].mean():5.2f} {Aktg_[:,t,c_].mean():5.2f} {Aktr_[:,t,c_].mean():5.2f}')
    print(t, ' | '.join(s_))
# integrated joint target deviation over steps 1-13 (rad): 0.05*sum(da)
dev_tg=0.05*(Aktg_-A0tg_)[:,1:14,:7].sum(1); dev_tr=0.05*(Aktr_-A0tr_)[:,1:14,:7].sum(1)
print('integrated robot0 joint deviation (rad) edited-orig, target mean', dev_tg.mean(0).round(3), 'max abs', np.abs(dev_tg).max(0).round(3))
print('train', dev_tr.mean(0).round(3))
# natural variation of integrated joint motion over steps 1-13 across training episodes
nat=0.05*A0tr_[:,1:14,:7].sum(1); print('natural std of integrated robot0 joint motion steps 1-13 (train):', nat.std(0).round(3))
# eef difference to handle at step 13 (how far the approach still has to go): typical d0
print('d0 at step 13 (train mean):', np.linalg.norm(fld(tr['obs'],'gripper0_to_handle0')[:,13],axis=1).mean().round(3))
```