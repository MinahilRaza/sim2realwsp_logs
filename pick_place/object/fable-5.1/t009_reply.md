HYPOTHESIS: The target carton is ~3.7 cm shorter (centre z 0.862 vs 0.881); the carton-height cue barely registers in the normalised inputs and the policy's descent depth and closing time are tied to the absolute hand configuration, so the hand stops ~1.5-2 cm too high relative to the shorter carton and closes on its top edge or on air.

The previous cell aborted before `disp_for` and the perturbation variants were defined, so I redefine them here using the cached arrays and run the sensitivity analysis: commanded vertical hand displacement (via the FK Jacobian) and gripper command on ~1100 recorded approach-phase observations, under target-like shifts of milk z / rel z versus shifts of eef z. A small response to the target-like shift and a larger response to the eef-z shift would confirm that the network keys its descent to absolute hand height rather than carton height.

```python
def disp_for(Oin):
    acts = policy_act(W, Oin)
    d = np.array([jac(Oin[k,14:21]) @ (0.05*acts[k,:7]) for k in range(len(Oin))])
    return d, acts
d0, a0 = disp_for(O)
variants = {}
Op = O.copy(); Op[:,9] -= 0.0185; variants['milk z -1.85cm'] = Op
Op = O.copy(); Op[:,2] += 0.0185; variants['rel z +1.85cm'] = Op
Op = O.copy(); Op[:,9] -= 0.0185; Op[:,2] += 0.0185; variants['both (target-like)'] = Op
Op = O.copy(); Op[:,51] += 0.0185; variants['eef z +1.85cm'] = Op
Op = O.copy(); Op[:,51] -= 0.0185; variants['eef z -1.85cm'] = Op
Op = O.copy(); Op[:,9] -= 0.05; Op[:,2] += 0.05; variants['both -5cm'] = Op
Op = O.copy(); Op[:,9] -= 0.0185; Op[:,2] += 0.0185; Op[:,51] += 0.0185; variants['both + eefz+1.85'] = Op
print(f'baseline: mean cmd dz per step {d0[:,2].mean()*1000:.2f} mm, mean grip a7 {a0[:,7].mean():.3f}')
for k, Op in variants.items():
    d, a = disp_for(Op)
    print(f'{k:20s}: delta cmd dz mean {1000*(d[:,2]-d0[:,2]).mean():+.3f} mm/step (median {1000*np.median(d[:,2]-d0[:,2]):+.3f}), delta dx {1000*(d[:,0]-d0[:,0]).mean():+.3f}, dy {1000*(d[:,1]-d0[:,1]).mean():+.3f}, delta a7 mean {(a[:,7]-a0[:,7]).mean():+.3f}')
```