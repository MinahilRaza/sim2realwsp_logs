HYPOTHESIS: The target carton is ~3.7 cm shorter (centre z 0.862 vs 0.881); the carton-height cue is only 0.23 std in the normalised milk-z input and the policy's descent depth and closing time are essentially tied to the absolute hand configuration, so the hand stops ~1.5-2 cm too high relative to the shorter carton and closes on its top edge or on air.

The FK model is accurate to 0.08 mm (base (-0.5, -0.1, 0.912), tool 0.2035 m), so I can convert commanded joint deltas into the commanded Cartesian hand displacement with a numerical Jacobian. I will now measure, on recorded approach-phase observations (before the fingers close), how much the commanded vertical hand velocity and the gripper command change when the carton-height inputs (milk z, milk_to_eef z) are shifted to the target values, versus when eef z is shifted, to see which inputs the network actually uses to decide descent and closing. If the hypothesis holds, the target-like shift of milk z/rel z will produce only a small extra descent command (a fraction of the 1.85 cm needed), while shifting eef z (perceived hand height) will produce a larger descent response.

```python
def jac(q, eps=1e-6):
    J = np.zeros((3,7)); p0 = eef_from_q(q)
    for k in range(7):
        dq = np.zeros(7); dq[k] = eps
        J[:,k] = (eef_from_q(q+dq) - p0)/eps
    return J
def cmd_disp(obs, act):
    # commanded eef displacement for the joint target (0.05*a)
    out = np.zeros((len(obs),3))
    for t in range(len(obs)):
        out[t] = jac(obs[t,14:21]) @ (0.05*act[t,:7])
    return out
# collect approach-phase steps from training: from step 30 to first grasp (or close) - use steps where finger>0.035 (open) and t>=30 and t< grasp
rows = []
for e in range(100):
    o = tr['obs'][e]; a = tr['actions'][e]; g = tr['phase_first_step'][e][1]
    tend = g if g > 0 else 150
    for t in range(30, min(tend, 150), 5):
        rows.append((e, t))
rows = np.array(rows); print('n approach samples', len(rows))
O = np.stack([tr['obs'][e,t] for e,t in rows]); A = np.stack([tr['actions'][e,t] for e,t in rows])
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
print(f'baseline: mean cmd dz per step {d0[:,2].mean()*1000:.2f} mm, mean grip a7 {a0[:,7].mean():.3f}')
for k, Op in variants.items():
    d, a = disp_for(Op)
    print(f'{k:20s}: delta cmd dz mean {1000*(d[:,2]-d0[:,2]).mean():+.3f} mm/step (median {1000*np.median(d[:,2]-d0[:,2]):+.3f}), delta dx {1000*(d[:,0]-d0[:,0]).mean():+.3f}, dy {1000*(d[:,1]-d0[:,1]).mean():+.3f}, delta a7 mean {(a[:,7]-a0[:,7]).mean():+.3f}')
```