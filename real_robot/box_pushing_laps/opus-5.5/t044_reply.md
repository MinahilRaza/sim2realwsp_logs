HYPOTHESIS: The confirmed causes are the ±0.15 per-axis velocity clip, which distorts the executed twist in 58% of steps, and 2-4 times more base latency, worst for sideways velocity (about 0.32 s extra). Fix A removes the distortion; the latency remains a separate cause.

The robot's walking controller tracks small commands proportionally in both environments (no deadband: 0.02-0.04 commanded → about 0.03 measured), so Fix A's halved small commands will be executed. I now want a fundamentally different second fix to compare against or combine with Fix A, aimed at the latency: making the policy anticipate where it will be once its delayed commands take effect. Velocity enters the policy's input linearly, so a first-order predictor can be built into W0: ee_to_box(t + τ) ≈ ee_to_box(t) + τ·(v + ω ẑ × p_box), with p_box approximated by its typical value. Before building it, I'll test offline whether this prediction is useful on target data. Feeding the policy the predicted geometry at t should reproduce the decision it actually made τ later (at t + τ) much better than its decision at t does. If agreement in the vy/wz command sign improves substantially, anticipation is worth an edit. If it barely improves, the policy's switching is driven by things the predictor cannot see (box motion, box_rot/goal rotation) and I'll drop it.

```python
tau=np.array([0.14,0.32,0.10])  # extra lag vx, vy, wz (s): target minus train lag
pbar=np.array([1.0,0.1])
def predict_obs(o, tau, use_rot=True):
    o=o.copy(); v=o[:,0:2]; w=o[:,5]
    o[:,19]+=tau[0]*v[:,0] - (tau[2]*w*pbar[1] if use_rot else 0)
    o[:,20]+=tau[1]*v[:,1] + (tau[2]*w*pbar[0] if use_rot else 0)
    return o
agree=[]
for k in range(16):
    o=G['obs'][k,:len(P[k])]; n=len(o)
    for H in [5,10,16]:
        a_t=np.clip(policy_forward(W,o[:n-H])[-1],-1,1); a_tH=np.clip(policy_forward(W,o[H:])[-1],-1,1)
        a_p=np.clip(policy_forward(W,predict_obs(o[:n-H],tau*H/16*0+H*0.02*np.ones(3)))[-1],-1,1)
        # prediction accuracy of ee_to_box
        e_err_t=np.abs(o[H:,19:21]-o[:n-H,19:21]).mean(); e_err_p=np.abs(o[H:,19:21]-predict_obs(o[:n-H],H*0.02*np.ones(3))[:,19:21]).mean()
        agree.append((k,H,np.mean(np.sign(a_t[:,1:3])==np.sign(a_tH[:,1:3])),np.mean(np.sign(a_p[:,1:3])==np.sign(a_tH[:,1:3])),
                      np.abs(a_t-a_tH)[:,:3].mean(),np.abs(a_p-a_tH)[:,:3].mean(),e_err_t,e_err_p))
ag=pd.DataFrame(agree,columns=['k','H','sign_agree_now','sign_agree_pred','mad_now','mad_pred','ee_err_now','ee_err_pred'])
print(ag.groupby('H').mean().round(4).drop(columns='k').to_string())
```