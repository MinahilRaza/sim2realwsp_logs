HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities and uses velocity/acceleration feedback for the arm; the target arm (2-step dead time + half stiffness) responds with ≈0.62× velocity and ≈0.53× acceleration, so the gripper cue fires early and the arm's bang-bang stabilisation turns into slow limit cycles.

The surrogate says a global velocity-input rescaling is harmful: it does shift the close height in the target plant (0.079 → 0.065) and raises target-plant success modestly at 1.3 (14% → 28%), but it wrecks the arm control (training-plant success 58% → 19%/1%/0%, horizontal offset at close growing), because the same velocity inputs drive the arm's feedback. The gripper and arm pathways therefore need different treatment; earlier counterfactuals showed the gripper is insensitive to joint_acc while the arm is very sensitive to it. I will now test single-factor edits in the surrogate on 100 starts in both plants: acceleration-input scaling (0.5, 1.9), output gain on the joint actions (1.3, 1.6), and a mild velocity scale 1.15, to learn which pathway helps the arm in the target plant without harming the training plant.

```python
def make_edit2(sv=1.0, sa=1.0, gain=1.0):
    Wn = make_edit(sv, sa)
    if gain!=1.0:
        W2=Wn['W2'].copy(); b2=Wn['b2'].copy(); W2[:7]*=gain; b2[:7]*=gain; Wn['W2']=W2; Wn['b2']=b2
    return Wn
import warnings; warnings.filterwarnings('ignore')
cands = {'acc x0.5':dict(sa=0.5), 'acc x1.9':dict(sa=1.9), 'gain 1.3':dict(gain=1.3), 'gain 1.6':dict(gain=1.6), 'vel 1.15':dict(sv=1.15)}
for name,kw in cands.items():
    Wn=make_edit2(**kw); r_tr,_=run_batch(Wn, AB_tr2, 0); r_tg,_=run_batch(Wn, AB_tg2, 2); results[name]=(r_tr,r_tg)
    report(name+' train-plant', r_tr); report(name+' target-plant', r_tg)
```