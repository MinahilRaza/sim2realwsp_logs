HYPOTHESIS: in the target the 2-step command delay plus the softer arm leave the hand too high and slow when the policy closes the gripper, so the grasp misfires. The hand knocks the carton over, and the gripper command then oscillates between open and close.

Target episodes 2 and 16 show the carton tipped over (z falls from 0.88 to 0.84 and the quaternion changes) after the gripper first closes at the wrong geometry. In ep 2 the close command comes at dist 0.094 and eef_z 0.969, where training closes only at about 0.055 and 0.93. After that a7 flips between ±1 about every 10 steps. I will first check that policy_act reproduces the recorded actions. Then I will compare the observations at the first close command in training and target, and measure how much each observation group (velocity, acceleration, gripper state and so on) drives a7, using counterfactual forward passes.

```python
import numpy as np
W = current_weights()
def acts(O):
    sh=O.shape; return policy_act(W, O.reshape(-1,64)).reshape(sh[0],sh[1],-1)
Ptr = acts(O_trall[:20]); Ptg = acts(O_tg)
print("policy_act reproduces recorded actions: train", np.abs(Ptr-A_trall[:20]).max(), " target", np.abs(Ptg-A_tg).max())

# First close command (a7>0.5) and observation at that moment, train vs target
def first_close(A):
    return [int(np.argmax(A[i,:,7]>0.5)) if (A[i,:,7]>0.5).any() else -1 for i in range(len(A))]
fc_tr = first_close(A_trall); fc_tg = first_close(A_tg)
print("first close step train(all 100) median", np.median(fc_tr), " target", fc_tg)
def state_at(O, steps):
    rows=[]
    for i,t in enumerate(steps):
        if t<0: continue
        o=O[i,t]
        rows.append([np.linalg.norm(o[0:3]), o[2], o[51], np.abs(o[35:42]).mean(), np.abs(o[42:49]).mean(), o[60]-o[61]])
    return np.array(rows)
S_tr=state_at(O_trall,fc_tr); S_tg=state_at(O_tg,fc_tg)
print("cols: |m2e| , m2e_z(grip frame), eef_z, mean|jvel|, mean|jacc|, grip width")
print(" train mean", S_tr.mean(0).round(3), " std", S_tr.std(0).round(3))
print(" target mean", S_tg.mean(0).round(3), " std", S_tg.std(0).round(3))

# Group sensitivity: replace group by its training mean (counterfactual) and measure mean |delta action|
groups = {k:v for k,v in sl.items()}
mu_tr = O_trall.reshape(-1,64).mean(0)
for name,O in [('train',O_trall[:20,:200]),('target',O_tg[:,:200])]:
    base = acts(O)
    print(name, "group -> mean|d a[0:7]|, mean|d a7|")
    for g,s in groups.items():
        O2=O.copy(); O2[:,:,s]=mu_tr[s]
        d=np.abs(acts(O2)-base)
        print(f"  {g:16s} {d[:,:,:7].mean():.3f} {d[:,:,7].mean():.3f}")
```