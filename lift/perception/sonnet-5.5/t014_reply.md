HYPOTHESIS: the +1.0 cm x-bias in the cube observations causes the failures through an off-center grasp, and the 3 mm noise on the same inputs is a secondary perturbation that mainly jitters joint 2.

Edit 1 is saved and backed up. Next I want to know how much the noise matters and whether a second edit would be justified. In the recorded hold phases the eef step jitter is only about 0.9 mm in the target against 0.5 mm in training, so the arm barely responds to the noise, but the action jitter is large on joint 2. I'll compute the sensitivity of each action dimension to a 3 mm shift on each axis separately. The same shift is applied to cube_pos and g2c, as the noise does. I'll do this for the bias-corrected policy, per phase, and see which axis drives the joint-2 jitter.

```python
W1e = current_weights()
a_clean = policy_act(W1e, O_tr.reshape(-1,60)).reshape(100,500,8)   # edited policy on clean train obs == original (b0 shift only matters with bias)
# note: edited policy on CLEAN obs differs from original (it expects biased input) -> use original policy on clean train obs as 'ref', edited policy on biased obs as 'target-like'
rows=[]
for k,ax in enumerate('xyz'):
    for sgn in [+1,-1]:
        O2 = O_tr.copy(); O2[...,k]+=sgn*SIG; O2[...,7+k]+=sgn*SIG; O2[...,0]+=BIAS if False else 0.010; O2[...,7]+=0.010
        a2 = policy_act(W1e, O2.reshape(-1,60)).reshape(100,500,8)
        rows.append((ax,sgn,a2-a_ref))
for pn,sl in ph.items():
    print('==',pn)
    for ax in 'xyz':
        d = np.concatenate([r[2][:,sl] for r in rows if r[0]==ax],axis=0)
        print(f'  3mm shift in {ax}: rms action change', np.sqrt((d**2).mean((0,1))).round(3), ' mean', d.mean((0,1)).round(3))
# how big is typical per-step action change in the policy's own clean trajectories (for scale)
da = np.diff(a_ref,axis=1)
print('clean train per-step action change rms (t>=200):', np.sqrt((da[:,200:]**2).mean((0,1))).round(3))
print('target recorded per-step action change rms (t>=200):', np.sqrt((np.diff(A_tg,axis=1)[:,200:]**2).mean((0,1))).round(3))
print('train recorded per-step action change rms (t>=200):', np.sqrt((np.diff(A_tr,axis=1)[:,200:]**2).mean((0,1))).round(3))
```