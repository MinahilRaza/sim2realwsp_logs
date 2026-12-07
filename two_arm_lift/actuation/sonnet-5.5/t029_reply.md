HYPOTHESIS: Robot0's joint controller is underdamped in the target (kp = 50, ζ ≈ 0.5). Repairing this needs two things: velocity damping on robot0's commands in the unsaturated regime, and bringing joint 1's saturated reach command back into range so that the damping and speed limit can act.

The variants separate the two mechanisms. Damping on all joints together with a joint-1 scale of 0.28 (V2) gives a good reach: robot0 deviation 10–23 mm, peak speed 0.43, hand settling at the trained distance (d0 0.058–0.065). Scaling joint 1 without damping (V4) leaves 41–52 mm of deviation, and damping with only a mild joint-1 scale (V3) leaves 41–52 mm. So both parts are needed. A plain 0.28 row scale on joint 1, however, cuts its commands by 60–70% in the grasp, lift and hold phases (e.g. lift 0.59 → 0.20), which is a large side effect. Before designing the joint-1 part more carefully, I need to know what the damping pathway itself costs. It requires 7 layer-0 and 7 layer-1 relay units, and no unit is redundant. I'll take the 7 least-influential units in each layer and replace each with its mean output, folded into the next layer's bias. Then I'll measure how much the policy's clipped actions change on all 12,000 recorded steps compared with the original network. If the mean absolute action change is small, e.g. below 0.03 per action dimension and well below the damping correction (about 0.2–0.4), repurposing is an acceptable price.

```python
allO=np.concatenate([tr['obs'].reshape(-1,119),tg['obs'].reshape(-1,119)]).astype(np.float64)
A_orig=np.asarray(policy_act(W0,allO))
def mean_replace(W, units0, units1):
    W={n:np.asarray(W[n]).copy() for n in NAMES}
    W['b1']=W['b1']+W['W1'][:,units0]@h0.mean(0)[units0]; W['W1'][:,units0]=0
    W['b2']=W['b2']+W['W2'][:,units1]@h1.mean(0)[units1]; W['W2'][:,units1]=0
    return W
u0=list(np.argsort(infl0)[:7]); u1=list(np.argsort(infl1)[:7])
print('units0',u0,'units1',u1)
for nm,(a0_,a1_) in [('layer0 only',(u0,[])),('layer1 only',([],u1)),('both',(u0,u1))]:
    Wm=mean_replace(W0,a0_,a1_); A=np.asarray(policy_act(Wm,allO))
    dA=np.abs(A-A_orig)
    print('%-12s mean|da| per dim r0 %s r1 %s | overall %.4f, 99pct %.3f'%(nm, dA[:,0:8].mean(0).round(3), dA[:,8:16].mean(0).round(3), dA.mean(), np.percentile(dA,99)))
```