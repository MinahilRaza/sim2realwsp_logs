HYPOTHESIS: the stiff target contact punishes lateral imprecision at the descent (wedges/push-outs) and after a loss the OOD cube quaternion freezes the policy; the policy's lateral control does not read mainly gripper_to_cube x/y, so amplifying those inputs is not the right lever.

Scaling W0 columns 7–8 by up to 3× raised the lateral eef command only from 3.3 to 4.3 mm/4 steps but increased the probability of closing early (0.03 → 0.24), the opposite of what is wanted, so the lateral error must be read largely from other channels (cube_pos, eef_pos, joint angles). I will compute the input sensitivity of the lateral eef command (through the fitted B map) on approach states with ≥1 cm offset, projected on the offset direction, to identify which input columns carry the lateral correction; then I can decide whether a lateral-gain edit is feasible at all or whether I should concentrate on the recovery (unfreeze) edit plus a wedge-release mechanism.

```python
J,x,h0,h1,out = jac(W, Os[:1500])
Jl = np.einsum('jk,njl->nkl', B[:7,:2], J[:,:7,:])   # [n,2,60] d(lateral cmd)/dx
uu = u[:1500]
Jproj = np.einsum('nk,nkl->nl', uu, Jl)  # sensitivity of 'toward cube' command to each normalised input
sens = Jproj.mean(0)*1000
order = np.argsort(-np.abs(sens))[:16]
print('mean d(lateral toward-cube cmd, mm)/d(normalised input):')
for t in order: print(f'  {names60[t]:22s} {sens[t]:+.3f}   std-of-input in approach {Os[:,t].std():.4f}')
# how are cube_pos x,y / eef_pos x,y / gtc x,y sensitivities related (should be opposite for eef vs cube if offset is computed as difference)
for a_,b_ in [(0,45),(1,46)]:
    print(f'{names60[a_]} {sens[a_]:+.3f}  {names60[b_]} {sens[b_]:+.3f}  gtc {names60[7+a_]} {sens[7+a_]:+.3f}')
```