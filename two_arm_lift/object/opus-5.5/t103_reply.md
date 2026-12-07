HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks. The hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

The run failed because in run 101 I reused the name `s_` as a temporary list, overwriting the global normalisation-std vector that `build_gate_band` and `fold_into_W0` read. The saved WG2 edit (built in run 98) is unaffected, and an in-order audit replay reproduces the same sequence. The unit re-selection itself found only marginally different units (per-unit approach effects about 0.017-0.021 for both sets), so the gain will be small. I'll restore `s_` from the normalisation constants and confirm it by re-deriving WV and WG2 exactly from it. I'll also scan all kernel functions for references to other globals I may have overwritten in recent runs. Then I'll rebuild WG3 and finish the comparison that was cut off.

```python
s_ = np.sqrt(np.asarray(NORM['obs_var'], dtype=np.float64) + float(NORM['epsilon'])) if 'obs_var' in NORM else None
print('NORM keys', list(NORM.keys()))
print('m_ matches obs_mean:', np.allclose(m_, np.asarray(NORM['obs_mean'])))
WV_chk = fold_into_W0(Wo, Av, cv); print('WV reproduced: max diff', max(float(np.max(np.abs(WV_chk[k_] - WV[k_]))) for k_ in WV))
WG2_chk = build_gate_band(WV, L0U, L1U, mu0, mu1); print('WG2 reproduced: max diff', max(float(np.max(np.abs(WG2_chk[k_] - WG2[k_]))) for k_ in WG2))
over = {'s_','a_','v_','R_','h','pz','e','r','u','x_','h0_','h1_','out_','pre0_','pre1_','O0_','q_','g_','O_','TR_','AC_','W_','D','G_','d_','n_','row','dq_','Q_','gs_','h1g','outg','ref_','m__','k_','f_','p0_','p1_','dz_'}
import types
hits_ = {}
for nm__, ob__ in list(globals().items()):
    if isinstance(ob__, types.FunctionType):
        cn = set(ob__.__code__.co_names) & over
        if cn: hits_[nm__] = sorted(cn)
print('functions referencing overwritten globals:', hits_)
```