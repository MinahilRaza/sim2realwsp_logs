HYPOTHESIS: The target gripper's fingers move ~2.5-3x slower. The policy's lift-and-go is a layer-1 population state entered on an arm-momentum schedule, and holding that population in its pre-lift state until the fingers reach the carton should restore the training-time grasp.

Pushing the layer-1 pre-activations along the mean activation change D barely changed the actions: z +2.4 → +1.8 mm/step at λ = 2 in seed 9. Many units are deeply saturated, so a push sized by activation differences (at most ±1.7) is too small in pre-activation units. The right push is in pre-activation space: Dp = mean(pre1 at onset+3 − pre1 at onset−6). At λ = 1 it moves the average pre-activations back to their pre-lift values. I'll repeat the counterfactual with -λ·Dp for λ = 0.5, 1, 1.5, using the lift-phase steps of seed 9 in the target and the post-contact steps in training. Success means the hand motion approaching the pre-lift pattern (~-0.2, -0.4, -1.0 mm/step) and the gripper command staying positive. If even the full pre-activation push cannot restore the pre-lift actions, the population approach is unworkable and I'll switch to an output-level design.

```python
_,_,_,P1all,_,_ = policy_forward(W, tr['obs'].reshape(-1,64)); P1all=P1all.reshape(100,500,256)
Dp = (np.array([P1all[k,t] for k,t in post_idx]) - np.array([P1all[k,t] for k,t in pre_idx])).mean(0)
print('Dp abs median', np.median(np.abs(Dp)).round(2), 'max', np.abs(Dp).max().round(2), 'n units |Dp|>1:', (np.abs(Dp)>1).sum())
def act_with_p1push(Wt, O, lam, vec):
    x,p0,hh0,p1,hh1,out = policy_forward(Wt, O)
    h1b = np.tanh(p1 - lam*vec[None,:])
    return np.clip(h1b@Wt['W2'].T + Wt['b2'], -1, 1)
for lam in [0,0.5,1,1.5]:
    print('seed9 target 66-83, lam',lam, summarize(act_with_p1push(W,Os,lam,Dp)))
for lam in [0,0.5,1,1.5]:
    print('train post-contact, lam',lam, summarize(act_with_p1push(W,Oon,lam,Dp)))
# a target example where closure is far: all target steps in a window after the premature lift for failures
```