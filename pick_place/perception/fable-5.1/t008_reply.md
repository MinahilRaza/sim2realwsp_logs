HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm bias plus σ≈3 mm white noise to the carton-position observation (milk_pos and coherent milk_to_eef_pos) throughout the episode, so the policy aims 2.1 cm off the true carton and grasps late or misses.

Two things to fix in my check: the recorded actions appear to be clipped versions of the network output (policy_forward returns pre-clip values with |a|≈2), and my "rel only" perturbation had a bug (it zeroed the rotated bias). I'll redo the counterfactual passes with clipping and the correct gripper-frame bias, and then compare per-field pathway strength. The expected outcome is that the relative field (0–2) carries a substantial part of the effect, since its normalisation std (4.5–8 cm) is small relative to the bias.

```python
Ar = tr['actions']
print('max |clip(A0)-recorded|', np.abs(np.clip(A0,-1,1)-Ar).max())
def perturbed(O, bias_abs=True, bias_rel=True, noise=0.0, seed=0):
    rng=np.random.default_rng(seed)
    P=O.copy()
    n = rng.normal(0,noise,size=O.shape[:-1]+(3,)) if noise>0 else np.zeros(O.shape[:-1]+(3,))
    P[...,7:10] += (b if bias_abs else 0) + n
    Rm = R.from_quat(O[...,52:56].reshape(-1,4)).as_matrix().reshape(O.shape[:-1]+(3,3))
    dw_rel = (b if bias_rel else 0) + n
    P[...,0:3] += np.einsum('...ji,...j->...i', Rm, np.broadcast_to(dw_rel, O.shape[:-1]+(3,)))
    return P
def fwdc(Wd,obs): return np.clip(fwd(Wd,obs),-1,1)
A0c = fwdc(W,O)
def report(name, P, Wd=W, ref=A0c):
    A = fwdc(Wd, P); d = A-ref
    print(f'{name:28s} pre-grasp mean|dA| arm {np.abs(d[mask_pre][:,:7]).mean():.4f} grip {np.abs(d[mask_pre][:,7]).mean():.4f} | grasped arm {np.abs(d[mask_grasp][:,:7]).mean():.4f} grip {np.abs(d[mask_grasp][:,7]).mean():.4f}')
    return A
report('bias abs only', perturbed(O, True, False))
report('bias rel only', perturbed(O, False, True))
report('bias both', perturbed(O, True, True))
report('noise 3mm only', perturbed(O, False, False, 0.003))
report('bias both + noise', perturbed(O, True, True, 0.003))
print('mean |A0c| pre-grasp arm', np.abs(A0c[mask_pre][:,:7]).mean(), 'grip', np.abs(A0c[mask_pre][:,7]).mean())
# W0 column norms for position-related inputs
cn = np.linalg.norm(W['W0'],axis=0)
for k in ['milk_to_eef_pos','milk_pos','eef_pos','milk_to_eef_quat','milk_quat','joint_pos','gripper_qpos']:
    print(k, cn[OBS_FIELDS[k]])
```