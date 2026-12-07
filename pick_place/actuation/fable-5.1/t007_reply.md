HYPOTHESIS: the target arm responds to joint commands with a ~2-step (100 ms) dead time and a reduced effective gain (~55–70% of the training displacement per step), while the gripper is unchanged; the policy, trained for an immediate full-strength response, mistimes and under-shoots its motions, so grasps happen late and often fail.

The gripper traces are identical in both environments (finger velocity −0.02, −0.041, −0.053… right after the close command), so only the arm channel is altered. For the arm, a sustained a=−1 from rest gives joint velocity 0, 0, 0, −0.048, −0.076, −0.092 … (asymptote ≈ −0.12 rad/s) in the target versus −0.088, −0.127, −0.145 … (≈ −0.159) in training; the first active step matches a critically damped kp=50 (ω≈7) response to an offset of only 0.028 rad instead of 0.05 — so there is both dead time and attenuation. I will now (a) fit an empirical linear impulse-response model of joint velocity on past actions per joint in both environments to quantify delay and gain robustly, and (b) look at how the 9 target failures unfold (phase timeline, carton height, gripper state) to see which part of the task breaks.

```python
from numpy.linalg import lstsq
def fit_ir(a, jv, K=8):
    # v[t+1] = c0*v[t] + sum_k g_k * a[t-k], per joint
    res=[]
    for j in range(7):
        X=[]; Y=[]
        for e in range(a.shape[0]):
            for t in range(K, 499):
                X.append(np.r_[jv[e,t,j], [a[e,t-k,j] for k in range(K)]]); Y.append(jv[e,t+1,j])
        X=np.array(X); Y=np.array(Y)
        c,_,_,_ = lstsq(X,Y,rcond=None)
        res.append(c)
    return np.array(res)
ir_tr = fit_ir(a_tr[:20], jv_tr[:20]); ir_tg = fit_ir(a_tg, jv_tg)
print('train: [c_v, g0..g7] per joint'); print(np.round(ir_tr,4))
print('target:'); print(np.round(ir_tg,4))
print('train DC gain sum g/(1-c):', np.round(ir_tr[:,1:].sum(1)/(1-ir_tr[:,0]),4))
print('target DC gain sum g/(1-c):', np.round(ir_tg[:,1:].sum(1)/(1-ir_tg[:,0]),4))
```