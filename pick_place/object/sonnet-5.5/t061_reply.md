HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. The saved gate, referenced to the carton top, fixes this by holding the gripper open until the hand is 2 cm below the top while the carton is in the start bin.

hand_shift_obs in 'full' mode moves the hand consistently: eef z, joint angles via the Jacobian pseudo-inverse, and the relative carton position. This allows a "continued descent" counterfactual. For each episode I start from the state where the original policy began the close that produced its first clamp and set the fingers fully open. I then lower the hand in 5 mm steps and record, at each depth:
- whether the gated policy commands close,
- the intended vertical motion,
- the resulting s.

The prediction is: no close while s > −2 cm, descent intended above that, and the policy's own close (or the gate release) firing within the first centimetre below −2 cm. Those clamps would land at about −2.5 to −3.5 cm. Episodes where the gated policy never closes, or turns upward above the threshold, would indicate a possible stall.

```python
def descent_probe(ob_state, Wn, shifts=np.arange(0,-0.0651,-0.005)):
    X_ = np.repeat(ob_state[None], len(shifts), 0)
    X_[:,O['gripper_qpos']] = np.array([0.04,-0.04]); X_[:,O['gripper_qvel']] = 0.0
    X_ = np.concatenate([hand_shift_obs(X_[i:i+1], shifts[i], 'full') for i in range(len(shifts))])
    a_ = np.clip(policy_forward(Wn, X_)[-1],-1,1)
    dz_ = dp_q(X_[:,O['joint_pos']], a_)[:,2]*1e3
    s_ = X_[:,iez]-(2*X_[:,imz]-0.80)
    return s_, a_[:,7], dz_
rows_=[]
for _,r_ in dfc.iterrows():
    D = tr if r_.env=='tr' else tg
    ob_state = D['obs'][int(r_.e), int(r_.t_on)]
    s_, gG, dzG = descent_probe(ob_state, WG)
    _, gO_, dzO = descent_probe(ob_state, Worig)
    ic = np.where(gG>0)[0]
    first = ic[0] if len(ic) else -1
    rows_.append(dict(env=r_.env, e=int(r_.e), succ=r_.succ, s_on=round(r_.s_on,3), s_close_gated=(round(float(s_[first]),3) if first>=0 else np.nan),
                      descend_above=(bool((dzG[:first]<0).all()) if first>0 else True), dz_med_above=(round(float(np.median(dzG[:first])),1) if first>0 else np.nan),
                      orig_close_at_0=bool(gO_[0]>0)))
dfp = pd.DataFrame(rows_)
print(dfp[dfp.env=='tg'].to_string())
d_=dfp[dfp.env=='tr']
print('TRAIN: n', len(d_), ' never closes within 6.5cm:', d_.s_close_gated.isna().sum(), ' s_close_gated pct10/50/90', np.nanpercentile(d_.s_close_gated,[10,50,90]).round(3), ' frac descending above', d_.descend_above.mean().round(2))
print('TRAIN gated close s < -0.02 frac:', (d_.s_close_gated< -0.0195).mean().round(2))
```