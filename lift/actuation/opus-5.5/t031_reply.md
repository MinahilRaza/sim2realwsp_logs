HYPOTHESIS: The 2-step action delay destabilises the policy's high-gain velocity-damping loop: what is a benign Nyquist dither in training becomes a slow, mildly unstable oscillation (period about 9-12 steps) in the target, and this oscillation, together with the early, high grasp, causes low holds, slips and missed grasps.

The linear model gave an important negative result. The position look-ahead (τ = 0.1 s) makes the target slow mode more unstable (hold |λ| 1.08 → 1.25), and so do velocity extrapolation and restoring the action gain ×2 (1.33). The reason is that extrapolating q + τv adds τ·∂a/∂q to the velocity feedback, which is the loop that is already too strong for the delay. Training's own loop is linearly unstable at Nyquist (the period-2 dither limit cycle), and a period-2 dither cannot be anticipated through a 2-step delay at all, because the pending actions alternate. So the cause-level fix is to make the policy's fast self-correction appropriate for a delayed plant: weaken its reading of the fast inputs (joint_vel and joint_acc columns of W0). I'll check in the linear model whether scaling those columns stabilises the target slow mode, and how much. I'll test scaling the joint_vel columns by α ∈ {0.75, 0.5, 0.25}, with and without scaling joint_acc, as a small hand-chosen set, on hold and approach states. An α that brings the median |λ| below 1 without creating a new unstable mode supports this fix; if no α in that range does, the velocity loop alone is not the cause.

```python
def scale_in(W, field, k, idx=None):
    W={kk:v.copy() for kk,v in W.items()}; sl=F[field]; cols=np.arange(sl.start,sl.stop) if idx is None else np.arange(sl.start,sl.stop)[idx]
    # x_j' = k*x_j + (k-1)*mu_j/s_j ... keep it a pure reading-scale of raw input: o' = k*o  -> x' = k*x + (k-1)*mu/s
    W0=W['W0']; W['b0']=W['b0']+W0[:,cols]@((k-1)*mu[cols]/s[cols]); W0[:,cols]*=k; return W
cands={}
for a_ in [1.0,0.75,0.5,0.25]:
    cands[f'vel*{a_}']=scale_in(Worig,'joint_vel',a_)
cands['vel*0.5,acc*0.5']=scale_in(scale_in(Worig,'joint_vel',0.5),'joint_acc',0.5)
cands['acc*0']=scale_in(Worig,'joint_acc',0.0)
for phase,S in [('hold',Shold_tg),('approach',Sapp_tg)]:
    for nm,W in cands.items():
        R=analyze(W,S,phase,pl,nsamp=100)
        print(phase,nm,{k:(np.median(v[:,0]).round(3),np.median(v[:,1]).round(3),(v[:,0]>1).mean().round(2)) for k,v in R.items()})
```