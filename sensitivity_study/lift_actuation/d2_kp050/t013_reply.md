HYPOTHESIS: A 2-step (100 ms) delay on all 8 action channels makes the reactive policy act on stale state; a first-layer look-ahead (constant-velocity extrapolation 0.1 s ahead) should restore the timing it was trained for.

In the target data the look-ahead explains 84% of the 2-step change in joint positions, 78% for eef_pos, 72% for eef orientation and 73% for finger positions. For gripper_to_cube_pos it explains only 2%, which I expect comes from the held-cube phase, where the cube moves with the gripper and is not static. During that phase the eef moves only about 2.7 mm per 2 steps, so the error is small. The extrapolation does not hold in the training environment (actions take effect immediately and the policy jitters), so some cost there is expected; it is reported but not scored. Next I'll implement the look-ahead as an exact fold into the first layer: W0' = W0 + W0·D⁻¹MD and b0' = b0 + W0·D⁻¹Mμ. I'll verify that this is numerically identical to running the original network on ô. Then I'll run the key offline check on the target rollouts, split by phase: the edited policy at o[t] should match the original policy at o[t+2] (the state where a[t] will actually be applied) more closely than the unedited policy at o[t] does.

```python
def fold_predictor(M, W=None):
    W = W or {n: load_original(n).astype(np.float64) for n in NAMES}
    W = {k: v.copy() for k, v in W.items()}
    A = (M * s[None,:]) / s[:,None]          # D^-1 M D  (x-space)
    c = (M @ mu) / s                          # D^-1 M mu
    W0 = W['W0']; W['W0'] = W0 + W0 @ A; W['b0'] = W['b0'] + W0 @ c
    return W
W_M1 = fold_predictor(M1)
out_a = policy_forward(W_M1, obs_tg[:3000])[5]
out_b = policy_forward(Worig, obs_tg[:3000] + obs_tg[:3000] @ M1.T)[5]
print('fold equivalence max diff', np.abs(out_a-out_b).max())

# phase labels for target
def phases(d):
    E=d['obs'].shape[0]; ph=np.zeros((E,500),int)
    for e in range(E):
        o=d['obs'][e]; a=d['actions'][e]; z=o[:,2]
        dist=np.linalg.norm(o[:,7:10],axis=1)
        tn = np.argmax(dist<0.03) if (dist<0.03).any() else 500
        tl = np.argmax(z>0.84) if (z>0.84).any() else 500
        ph[e,:tn]=0; ph[e,tn:tl]=1; ph[e,tl:]=2
    return ph
PH_tg = phases(tg); PH_tr = phases(tr)

def delay_metric(W, d, ph, lag=2):
    ob=d['obs']; E=ob.shape[0]
    a_now = policy_forward(W, ob[:,:-lag].reshape(-1,60))[5].reshape(E,500-lag,8)
    a_ref = policy_forward(Worig, ob[:,lag:].reshape(-1,60))[5].reshape(E,500-lag,8)
    err = np.abs(a_now-a_ref); P = ph[:,:-lag]
    rows={}
    for p,nm in enumerate(['approach','grasp','lifted']):
        m=P==p
        rows[nm]=np.r_[err[m][:,:7].mean(), err[m][:,7].mean(), m.sum()]
    rows['all']=np.r_[err[...,:7].mean(), err[...,7].mean(), err[...,0].size]
    return pd.DataFrame(rows, index=['arm_MAE','grip_MAE','n']).T.round(4)
print('BASELINE original pi(o[t]) vs pi(o[t+2]) on target'); print(delay_metric(Worig, tg, PH_tg))
print('LOOKAHEAD M1 pi_edit(o[t]) vs pi(o[t+2]) on target'); print(delay_metric(W_M1, tg, PH_tg))
```