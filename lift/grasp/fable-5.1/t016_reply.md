HYPOTHESIS: the policy's gripper decision has a strong self-reinforcing dependence on the finger positions (P(close)=0.87–0.97 whenever fingers read "closed", regardless of cube distance up to 6 cm), and its lift decision requires both fingers to read closed; in the target's stiff-contact world this produces permanent deadlocks (closed fingers next to an un-grasped cube, or one finger blocked open) that in training resolved by themselves because the soft cube dropped out.

The table confirms the feedback: with open fingers the close probability falls properly with distance (0.64 at d<1 cm → 0.03 at 4–6 cm), but with closed fingers it stays at 0.87–0.97 out to 6 cm and 0.64 out to 10 cm. The four target deadlock states all produce a_grip ∈ [0.33, 0.81] from the current weights. Now I will localise the pathway: compute the analytic input–output Jacobian (chain rule through the two tanh layers, forward computation only) of a_grip and of the arm actions with respect to the normalised inputs, averaged over phases (approach with open fingers, closing, hold, target deadlocks), to see how much a_grip is driven by gripper_qpos versus gripper_to_cube_pos, and run the counterfactual: in the deadlock states, replace the finger readings with symmetric / open values and check whether a_grip flips sign and whether the arm action turns into a lift.

```python
W0,b0,W1,b1,W2,b2 = [load(n) for n in ['W0','b0','W1','b1','W2','b2']]
def jac(obs):
    x,pre0,h0,pre1,h1,out = policy_forward(current_weights(), obs)
    # out = W2 h1 + b2 ; dh1/dpre1 = 1-h1^2 ; pre1 = W1 h0 + b1 ; dh0/dpre0 = 1-h0^2 ; pre0 = W0 x + b0
    J = np.einsum('kj,nj,ji,ni,il->nkl', W2, 1-h1**2, W1, 1-h0**2, W0)  # [n,8,60]
    return J, x, h0, h1, out
names60 = sum([[f'{k}{j}' for j in range(v.stop-v.start)] for k,v in OBS_FIELDS.items()],[])
# phase masks on training data
closed = sep_tr<0.06; openf = sep_tr>0.075
ph = {'approach(open,d>0.03)': ontable & openf & (d_tr>0.03), 'closing(open,d<0.02)': ontable & openf & (d_tr<0.02), 'hold(lifted)': Str.astype(bool), 'closed on table d>0.025': ontable & closed & (d_tr>0.025)}
rng=np.random.default_rng(0)
for k,m in ph.items():
    idx = rng.choice(np.where(m)[0], min(2000,m.sum()), replace=False)
    J,x,h0,h1,out = jac(Otr[idx])
    Jg = J[:,7,:]  # grip
    sens = np.abs(Jg).mean(0)
    top = np.argsort(-sens)[:10]
    print(f'{k} n={m.sum()}: top |dgrip/dx|:', [(names60[t], sens[t].round(3), Jg[:,t].mean().round(3)) for t in top])
# deadlock states
for kk,(i,t0,t1) in {'ep16':(16,150,400),'ep18':(18,150,330),'ep15':(15,150,480)}.items():
    O = tg['obs'][i,t0:t1]
    J,x,h0,h1,out = jac(O); Jg=J[:,7,:]; sens=np.abs(Jg).mean(0); top=np.argsort(-sens)[:8]
    print(f'target {kk} deadlock: mean a_grip {out[:,7].mean():.2f} top:', [(names60[t], Jg[:,t].mean().round(3)) for t in top])
```