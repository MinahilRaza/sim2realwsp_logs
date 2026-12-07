HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handles 2.8 cm higher, handles 1.4 cm farther out), and the policy's descent, gripper-closing height and hold height are set mostly in absolute robot coordinates (they shift only about 1 cm when the handle is raised 2.8 cm, and ignore pot_z), so the open gripper lands on the raised, wider rim and stalls, and the lifted pot ends with too little clearance.

The probe shows the descent is essentially feed-forward: the network commands a 10-28 mm downward offset at every virtual height, with no height at which it stops, so in training the descent is ended by contact with the handle and by the gripper closing. The gripper-close decision does depend on height, but mostly on absolute height: raising the handle inputs by 2.8 cm shifts the closing height by only about 1 cm, and pot_z has almost no influence. So the network's vertical reference is its own proprioception, which explains both the rim collision and the low hold. Before designing an edit I want three more facts: how the horizontal (radial) approach responds to the handle being 1.4 cm farther out, whether the vertical reference is read from eef_pos or from the joint angles, and whether the pot is heavier in the target (from the commanded offsets needed to hold it). I will also save the notes.

```python
notes = """# NOTES (kept across restarts)
## Findings (runs 1-8)
- Data: train 100 eps (85% success at last step), target 20 eps (10 succ / 10 fail, selected).
- TARGET GEOMETRY (exact, constant): pot body half-size 0.084 (train 0.07). Pot centre rests at z=0.884 (train 0.870).
  Handle sites in pot frame (0, +-0.169, 0.074) (train (0, +-0.1549, 0.060)) -> handles +2.8 cm in world z at rest, +1.4 cm radially out,
  spacing 0.338 (train 0.310). Rim top world z 0.968 (train 0.94). Pot bottom is 0.158 below handle (train 0.13).
- Failure 1 (9/10 failures): both grippers STALL ~2 cm above / 5 cm inside the handle bar (eef z~0.977), commands keep pushing down
  (shoulder action saturated +1, intended -2 cm offset) with zero motion -> inner finger sits on the raised/wider rim. Gripper stays open.
- Failure 2 (seed 11 + thin margins): hold height is absolute (eef z~1.075 in both envs) -> target pot bottom only ~12 cm up (train 14.3); seed 11 ends 9.7 cm.
- Kinematics: Panda DH (remembered) + fitted base pos (0,-+0.56,0.912), tool offset 0.2035 along z7, validated rms 0.08 mm. Functions panda_fk, fk_eef, jac_pos, ik_shift.
- Probe (virtual gripper height sweep on train obs): descent command is feed-forward (-10..-28 mm at all heights). Gripper-close height shifts only ~1 cm
  when handle inputs raised 2.8 cm; pot_z input has ~no effect. => vertical reference is mostly absolute (proprioception).
## Plan
- Candidate fix A: affine re-reading of inputs in W0/b0 (change of coordinates mapping the bigger pot onto the training pot:
  each gripper perceived 2.8 cm lower and 1.4 cm radially inward, handles/pot shifted consistently, joints via Jacobian).
- Compare with alternative(s); verify by forward passes.
"""
open('/work/notes.md', 'w').write(notes)

# (1) pot weight: hold-phase commanded offsets, train vs target successes
def hold_stats(obs, act, sel, sl=slice(350, 499)):
    out = []
    for r in (0, 1):
        Jp, _ = jac_pos(obs[sel][:, sl, F[f'robot{r}_joint_pos']], r)
        iz = np.einsum('...ij,...j->...i', Jp, 0.05 * act[sel][:, sl, 8*r:8*r+7])
        out.append(np.median(iz.reshape(-1, 3), 0) * 1000)
    return out
tr_s = np.where(tr['success'] == 1)[0]
print('hold-phase intended eef offset (mm) [r0, r1]: train successes', hold_stats(obs_tr, act_tr, tr_s))
print('                                              target successes', hold_stats(obs_tg, act_tg, succ_i))
print('hold-phase joint action medians r0: train', np.median(act_tr[tr_s][:, 350:, :8].reshape(-1, 8), 0), '\n                                 target', np.median(act_tg[succ_i][:, 350:, :8].reshape(-1, 8), 0))
print('hold-phase joint action medians r1: train', np.median(act_tr[tr_s][:, 350:, 8:].reshape(-1, 8), 0), '\n                                 target', np.median(act_tg[succ_i][:, 350:, 8:].reshape(-1, 8), 0))
print('hold pot z: train', np.median(obs_tr[tr_s][:, 350:, 2]), ' target', np.median(obs_tg[succ_i][:, 350:, 2]),
      '| eef0 z', np.median(obs_tr[tr_s][:, 350:, 56]), np.median(obs_tg[succ_i][:, 350:, 56]), '| eef1 z', np.median(obs_tr[tr_s][:, 350:, 106]), np.median(obs_tg[succ_i][:, 350:, 106]))
print('hold handle z: train h0', np.median(obs_tr[tr_s][:, 350:, 9]), 'h1', np.median(obs_tr[tr_s][:, 350:, 12]), ' target h0', np.median(obs_tg[succ_i][:, 350:, 9]), 'h1', np.median(obs_tg[succ_i][:, 350:, 12]))

# (2) which proprioceptive input carries the vertical reference? perturb at train obs, t=25/30, effect on gripper command and z-offset
def prop_variant(obs, r, dz, mode):
    full = move_robot(obs, r, np.array([0, 0, dz])); o = obs.copy()
    if mode == 'full': return full
    if mode == 'eef_only':
        o[..., F[f'robot{r}_eef_pos']] = full[..., F[f'robot{r}_eef_pos']]
    if mode == 'g2h_only':
        o[..., F[f'gripper{r}_to_handle{r}']] = full[..., F[f'gripper{r}_to_handle{r}']]
    if mode == 'joints_only':
        for k in ('joint_pos', 'joint_pos_cos', 'joint_pos_sin'): o[..., F[f'robot{r}_{k}']] = full[..., F[f'robot{r}_{k}']]
    if mode == 'eef+g2h':
        o[..., F[f'robot{r}_eef_pos']] = full[..., F[f'robot{r}_eef_pos']]; o[..., F[f'gripper{r}_to_handle{r}']] = full[..., F[f'gripper{r}_to_handle{r}']]
    return o
for t in (25, 30):
    base = obs_tr[:, t]; i0b, i1b, g0b, g1b = intended(W_orig, base)
    print(f'\n t={t}: effect of lowering the perceived gripper by 2.8 cm (robot r only), median change in [own grip cmd, own z-offset mm, own radial... ]')
    for r in (0, 1):
        for mode in ('full', 'joints_only', 'eef_only', 'g2h_only', 'eef+g2h'):
            o = prop_variant(base, r, -0.028, mode); i0, i1, g0, g1 = intended(W_orig, o)
            dg = (g0 - g0b) if r == 0 else (g1 - g1b); dzc = ((i0 - i0b) if r == 0 else (i1 - i1b))[:, 2] * 1000
            print(f'   robot{r} {mode:12s}: d grip {np.median(dg):+.2f} (mean {dg.mean():+.2f})   d z-offset {np.median(dzc):+.1f} mm')
```