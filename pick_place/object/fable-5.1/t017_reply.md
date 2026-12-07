HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy's grasp is a saturated, velocity-fed ballistic plunge-and-close pattern whose depth relative to the carton is not regulated by the carton-height cue (rel z contributes weakly and in the "closer → plunge harder" sense), so on the shorter carton the fingers close around the carton's top edge.

Perceiving the fingers as open does not prolong the plunge (it weakens it), so finger closure is not the reversal trigger; the reversal is part of the velocity/config-driven pattern. Before choosing an edit I need to see the actual switching structure: I will print, for seed 1 (train and target), the pre-clip outputs of the vertical joints (j2, j4, j6) and the gripper during steps 85-115 together with the joint velocities of j2/j4, rel z, and hand height, to see which output flips sign at plunge onset and at the reversal, and how the pre-clip gripper output builds up to the close. This tells me which output pathway (and how far from saturation) I can shift to delay the close/reversal by the few steps needed for ~2 cm extra descent.

```python
for label, D, e in [('TRAIN', TR, 1), ('TARGET', TG, list(seeds).index(1))]:
    o = D['obs'][e]; a = D['actions'][e]
    x, pre0, h0, pre1, h1, out = policy_forward(W, o[80:116])
    J_dz = np.array([jac(o[t,14:21]) @ (0.05*a[t,:7]) for t in range(80,116)])[:,2]
    print(label, 'seed 1 (steps 80-115)')
    hdr = 't    eefz   relz   vz(mm)  vj2    vj4    | pre j1   j2    j3    j4    j5    j6    j7   grip | cmd dz'
    print(hdr)
    for k,t in enumerate(range(80,116)):
        vz = 1000*(o[t,51]-o[t-1,51])
        print(f'{t:3d} {o[t,51]:.3f} {o[t,2]:.3f} {vz:6.1f} {o[t,36]:6.2f} {o[t,38]:6.2f} | ' + ' '.join(f'{v:5.2f}' for v in out[k]) + f' | {1000*J_dz[k]:6.1f}')
    print()
```