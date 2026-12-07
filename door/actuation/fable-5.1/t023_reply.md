HYPOTHESIS: The policy infers task phase (keep turning vs. pull/hold) from the arm posture rather than from the hinge/handle angles; in the target the posture drifts ~9σ along the "pulling" direction during the turn (compliant/latent actuation), so the policy pulls while the latch is still engaged.

The per-phase table reveals a trade-off: edits that blind the policy to the posture drift (projection, quaternion attenuation) restore turning effort at the stall, but in the open phase (hinge > 0.3) they raise a[1] from −0.05 to +0.15…+0.4, i.e. the policy would partly stop pulling/holding the open door, which could let the door swing back — so posture is also the policy's cue for "door open/pull", and I must check what other cues it has. I will run counterfactuals on training open-phase and release-phase observations: set hinge_qpos to a closed value, or set the posture back to turn-phase values, or set handle_qpos to a turn value, and see which cue controls a[1]; if hinge_qpos carries little weight, the edit should additionally make the policy read the hinge (a direct, physically correct cue) to decide pulling.

```python
Oop = O_tr[pm_tr['open']]; Orel = O_tr[pm_tr['release']]
Oturn_ref = O_tr[mt_tr]
rng = np.random.default_rng(2)
def cf(Obase, mods, label):
    Oc = Obase.copy()
    for cols, src in mods:
        if callable(src): Oc[:, cols] = src(Oc[:, cols])
        else: Oc[:, cols] = src[rng.integers(0, len(src), len(Oc))][:, cols]
    a = policy_act(W, Oc); print(f'{label:55s} a1 {a[:,1].mean():+.2f} a0 {a[:,0].mean():+.2f} a7 {a[:,7].mean():+.2f}')
print('--- training OPEN phase (hinge>0.3): base'); cf(Oop, [], 'base')
cf(Oop, [([6], lambda v: np.full_like(v, 0.04))], 'hinge set to 0.04')
cf(Oop, [([13], lambda v: np.full_like(v, 1.0))], 'handle set to 1.0')
cf(Oop, [([6], lambda v: np.full_like(v, 0.04)), ([13], lambda v: np.full_like(v, 1.0))], 'hinge 0.04 + handle 1.0')
cf(Oop, [(post_cols, Oturn_ref)], 'posture -> turn-phase posture')
cf(Oop, [(list(range(0, 13)) + list(range(49, 52)), Oturn_ref)], 'door/handle/eef positions -> turn-phase')
cf(Oop, [(post_cols + list(range(35, 49)), Oturn_ref)], 'posture + vel/acc -> turn-phase')
print('--- training TURN phase: base'); cf(Oturn_ref, [], 'base')
cf(Oturn_ref, [([6], lambda v: np.full_like(v, 0.35))], 'hinge set to 0.35')
cf(Oturn_ref, [([13], lambda v: np.full_like(v, 1.5))], 'handle set to 1.5')
cf(Oturn_ref, [(post_cols, Oop)], 'posture -> open-phase posture')
cf(Oturn_ref, [(list(range(0, 13)) + list(range(49, 52)), Oop)], 'door/handle/eef positions -> open-phase')
```