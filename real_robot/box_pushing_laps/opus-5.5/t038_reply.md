HYPOTHESIS: On the robot the policy spends about 4x more time (10.6% vs 2.4%) in a sideways "sweep-left" mode (vy = +1, wz = +1, arm swung left and extended), and 18% of all box motion happens in it (vs 6% in training). The robot's slower, delayed base response keeps the geometry from changing as fast as the policy expects, so the policy re-enters this mode repeatedly and the hand knocks the box around.

The mode analysis shows a qualitative shift in behaviour on the robot. The "arm swung left + extended" mode is 4x more common, comes in 3.4x more episodes per minute, and is a sideways left sweep (vy = +1) rather than the forward approach (vx = +1, vy ≈ 0) it is in training. The strongest input to the velocity outputs is last_action, so the policy's persistence in or switching between modes runs through its self-feedback. Next I'll measure that loop directly with finite-difference forward passes on recorded states. For the velocity and sh0/el0 outputs I'll compute the matrix of output changes with respect to the last_action inputs, in both environments. That tells me whether the loop latches (self-gain > 1), smooths (0-1) or oscillates (< 0), and how it couples vy, wz and the arm. Latching feedback would explain why a delayed robot response keeps the policy committed to a mode longer. It would also mean any output rescaling must be matched by compensating the last_action input columns.

```python
def fd_jac(obs, in_idx, out_idx, eps=0.05):
    base=policy_forward(W,obs)[-1]
    J=np.zeros((len(out_idx),len(in_idx)))
    Jall=[]
    for c,i in enumerate(in_idx):
        o=obs.copy(); o[:,i]+=eps; d=(policy_forward(W,o)[-1]-base)/eps
        Jall.append(d[:,out_idx])
    return np.stack(Jall,-1)  # N x out x in
in_idx=list(range(34,42)); out_idx=list(range(8))
Jt=fd_jac(tg_s[:5000],in_idx,out_idx); Jr=fd_jac(tr_s[:5000],in_idx,out_idx)
lab=['vx','vy','wz','sh0','sh1','el0','el1','wr0']
print('d out / d last_action  (median over states) TARGET'); print(pd.DataFrame(np.median(Jt,0),index=lab,columns=['l_'+x for x in lab]).round(3).to_string())
print('TRAIN'); print(pd.DataFrame(np.median(Jr,0),index=lab,columns=['l_'+x for x in lab]).round(3).to_string())
print('diag self-gain pct10/50/90 target', np.round(np.percentile(np.stack([Jt[:,i,i] for i in range(8)],1),[10,50,90],0),2))
```