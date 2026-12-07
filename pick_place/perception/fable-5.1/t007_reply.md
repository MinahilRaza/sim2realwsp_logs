HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm bias plus σ≈3 mm white noise to the carton-position observation (milk_pos and the coherent milk_to_eef_pos), persisting through the whole episode, so the policy aims 2.1 cm off the true carton and grasps late or misses.

The perturbation persists while the carton is held (3 mm jitter vs 0.2 mm in training). The bias expressed in the gripper frame during reach is tight: (0.008, −0.019, 0.005) ± (0.004, 0.001, 0.002) m, because the gripper's orientation hardly varies — so a constant correction of the relative field would be nearly exact. Next I measure how the policy's actions respond to the bias and noise via counterfactual forward passes on training observations: bias on milk_pos only, on milk_to_eef_pos only, both, and noise, reporting the action change by phase (before grasp / during carry) and especially the gripper command and arm joint commands; this tells me which input pathway carries the damage and whether the bias or the noise is the main problem.

```python
def fwd(Wd, obs): return policy_forward(Wd, obs.reshape(-1,64))[-1].reshape(obs.shape[:-1]+(8,))
O = tr['obs']  # (100,500,64)
A0 = fwd(W, O)
print('max |A0-recorded|', np.abs(A0-tr['actions']).max())
def perturbed(O, bias_abs=True, bias_rel=True, noise=0.0, seed=0):
    rng=np.random.default_rng(seed)
    P=O.copy()
    n = rng.normal(0,noise,size=O.shape[:-1]+(3,)) if noise>0 else np.zeros(O.shape[:-1]+(3,))
    bw = b if bias_abs else np.zeros(3)
    dw = bw + n   # world-frame perturbation
    P[...,7:10] += dw
    # gripper-frame version for rel field
    Rm = R.from_quat(O[...,52:56].reshape(-1,4)).as_matrix().reshape(O.shape[:-1]+(3,3))
    dg = np.einsum('...ji,...j->...i', Rm, dw if bias_rel else (n))
    if not bias_rel and noise==0: dg = np.zeros_like(dg)
    P[...,0:3] += dg
    return P
pre = ~ph_tr[:,:,1].any(-1)  # not used
# masks: before grasp onset, during grasp
gfirst = tr['phase_first_step'][:,1]
T = np.arange(500)[None,:]
mask_pre = (T < np.where(gfirst<0, 500, gfirst)[:,None])
mask_grasp = ph_tr[:,:,1]
def report(name, P):
    A = fwd(W, P); d = A-A0
    print(f'{name:28s} pre-grasp mean|dA| arm {np.abs(d[mask_pre][:,:7]).mean():.4f} grip {np.abs(d[mask_pre][:,7]).mean():.4f} | grasped arm {np.abs(d[mask_grasp][:,:7]).mean():.4f} grip {np.abs(d[mask_grasp][:,7]).mean():.4f}')
    return A
report('bias abs only', perturbed(O, True, False))
report('bias rel only', perturbed(O, False, True))
report('bias both', perturbed(O, True, True))
report('noise 3mm only', perturbed(O, False, False, 0.003))
report('bias both + noise', perturbed(O, True, True, 0.003))
print('typical |A0| pre-grasp arm', np.abs(A0[mask_pre][:,:7]).mean(), 'grip', np.abs(A0[mask_pre][:,7]).mean())
```