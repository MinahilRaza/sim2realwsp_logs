HYPOTHESIS: the target adds a constant +1.0 to +1.2 cm bias in x and white noise of about 3 mm per axis to the cube_pos and gripper_to_cube_pos observations, and the bias makes the policy push the held cube sideways until it slips out.

The reward inversion gives the true gripper-to-cube distance, and it implies the observed g2c is offset by about (+0.012, +0.001, −0.002) in the target. The training fit gives (0.0015, 0, −0.002), a geometry constant, so the net bias is about +1.0 cm in x. With the observation shifted, the policy thinks the cube is 1 cm further in +x than it really is, which would drive the eef off-center during both the reach and the hold. Before editing I'll run counterfactual forward passes on the training observations to see what each factor does to the actions: bias only, noise only, and both. I'll look at which action dimensions change, and by how much, in the reach/grasp phase and in the hold phase.

```python
W = current_weights()
obs_tr = O_tr.reshape(-1,60).astype(np.float64)
a_ref = policy_act(W, obs_tr).reshape(100,500,8)
print('policy_act reproduces recorded train actions: max abs diff', np.abs(a_ref-A_tr).max())
rng = np.random.default_rng(0)
BIAS = 0.0104; SIG = 0.003
def perturb(O, bias=0.0, sig=0.0, rng=rng):
    O2 = O.copy()
    n = rng.normal(0, sig, size=O[...,0:3].shape) if sig>0 else np.zeros_like(O[...,0:3])
    O2[...,0:3] += n; O2[...,7:10] += n
    O2[...,0] += bias; O2[...,7] += bias
    return O2
variants = {'bias':(BIAS,0.0), 'noise':(0.0,SIG), 'both':(BIAS,SIG)}
ph = {'reach t<90':slice(0,90), 'grasp/lift 90-200':slice(90,200), 'hold 200-500':slice(200,500)}
for vn,(b,s) in variants.items():
    O2 = perturb(O_tr,b,s)
    a2 = policy_act(W, O2.reshape(-1,60)).reshape(100,500,8)
    print(f'== {vn}')
    for pn,sl in ph.items():
        d = (a2-a_ref)[:,sl]
        print(f'  {pn:20s} mean shift', d.mean((0,1)).round(3), ' rms', np.sqrt((d**2).mean((0,1))).round(3))
print('ref action rms (hold):', np.sqrt((a_ref[:,200:]**2).mean((0,1))).round(3), ' mean', a_ref[:,200:].mean((0,1)).round(3))
```