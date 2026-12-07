HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy's close command fires at the same step and the same absolute hand height (eef z ≈ 0.944, train and target matched to within 2 mm) regardless of the carton, because the trigger is an arm-configuration/velocity-based timed sequence, so on the shorter carton the fingers close around the top edge (grip site ~1 cm below the top instead of ~4 cm).

The matched events are conclusive: the close fires at the same step (±2) and hand height in both environments while rel z is 0.0185 larger in the target — the policy ignores the carton-height cue for the grasp trigger. A fix must therefore shift the whole plunge/close ~2 cm lower. I will test whether the configuration pathway can do this: on slow-approach samples (steps 30-85, before the plunge), perceive the arm as 2 cm higher using two joint-space directions (Jacobian pseudo-inverse δq, and the policy's own descent direction from the recorded joint velocities during plunges) and measure the change in commanded dz and in the horizontal command; a coherent, sign-consistent increase in descent (more negative dz, scaling with 1/2/3 cm) would show the approach is a config servo that this edit can lower.

```python
# approach samples (train): before plunge: t in [30, close-10], xy dist > 0.03
rows_a = []
for r in rec_tr:
    e, tc = int(r[0]), int(r[1])
    for t in range(30, tc-8):
        rows_a.append((e,t))
rows_a = np.array(rows_a); Oa = np.stack([TR['obs'][e,t] for e,t in rows_a]); print('approach samples', len(Oa))
d0a, a0a = disp_for(Oa)
print('baseline approach cmd dz pct 10/50/90 (mm):', np.percentile(1000*d0a[:,2],[10,50,90]))
# policy's own descent direction: mean joint delta during plunge steps (train)
plunge_dq = []
for r in rec_tr:
    e, tc = int(r[0]), int(r[1]); o = TR['obs'][e]
    plunge_dq.append(o[tc+3,14:21]-o[tc-3,14:21])
plunge_dq = np.mean(plunge_dq, axis=0); print('mean plunge joint delta over 6 steps:', plunge_dq)
def perceive_higher_dir(Oin, dz, dirv):
    Op = Oin.copy()
    for k in range(len(Oin)):
        q = Oin[k,14:21]; J = jac(q); scale = dz / (J[2] @ dirv)   # dirv*scale raises hand by dz
        dq = dirv*scale
        Op[k,14:21] = q + dq; Op[k,21:28] = np.cos(q+dq); Op[k,28:35] = np.sin(q+dq); Op[k,51] += dz
    return Op
for dz in [0.01, 0.02, 0.03]:
    d, a = disp_for(perceive_higher(Oa, dz)); dd = 1000*(d[:,2]-d0a[:,2])
    d2, a2 = disp_for(perceive_higher_dir(Oa, dz, -plunge_dq)); dd2 = 1000*(d2[:,2]-d0a[:,2])
    print(f'perceive +{dz*100:.0f}cm: pinv dir: dz delta pct {np.percentile(dd,[10,50,90])}, dxy |delta| mean {1000*np.abs(d[:,:2]-d0a[:,:2]).mean():.2f} | plunge dir: dz delta pct {np.percentile(dd2,[10,50,90])}, dxy |delta| {1000*np.abs(d2[:,:2]-d0a[:,:2]).mean():.2f}')
# per-joint importance for dz during approach
print('per joint +0.05 rad (pos+cos+sin consistent) -> mean delta dz (mm), delta a7:')
for j in range(7):
    Op = Oa.copy(); Op[:,14+j] += 0.05; Op[:,21+j] = np.cos(Op[:,14+j]); Op[:,28+j] = np.sin(Op[:,14+j])
    d, a = disp_for(Op); print(f'  j{j+1}: dz {1000*(d[:,2]-d0a[:,2]).mean():+.2f} (|.| {1000*np.abs(d[:,2]-d0a[:,2]).mean():.2f}), a7 {(a[:,7]-a0a[:,7]).mean():+.3f};  J_z (m/rad) mean {np.mean([jac(q)[2,j] for q in Oa[::40,14:21]]):+.3f}')
```