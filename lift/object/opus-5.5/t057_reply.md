HYPOTHESIS: The target cube is larger and much heavier. In carry, the extra payload torque makes the arm sag (~3.5 mm), and the network's reaction to the larger cube's wider finger reading lowers it a further ~2 mm or more. Weak target episodes end at the 0.84 m threshold; ep2 fails separately from an approach collision.

The independent re-derivation of the extra load matches the stored estimate almost exactly. The model fits the joint dynamics nearly perfectly (R² ≈ 1.000 per joint, training carry). It gives dA_re = [0.000, −0.093, −0.006, 0.049, −0.001, 0.048, −0.001], lift-equivalent 0.0692 (bootstrap 5–95%: 0.0678–0.0707), versus 0.0689 stored. The load term in E1/E2 is therefore firmly supported, and E2's 1.45 factor is backed by the F_size equivalence (~1.49). One last robustness check before finalizing, phase by phase in both environments:
- the action change in approach, in the gate transition (unit 125 between −0.9 and 0.9), in carry, and in gate-on states with the cube still on the table;
- confirmation that the gripper command is never changed;
- how often the gate is not fully on while the cube is lifted, since that would make the feedforward drop out mid-carry.

If everything outside the gate-on phases is ≈0 and the gate stays saturated through carry, I will re-save the identical E2 arrays in this run. That gives a clear code-run record of the submitted edit, and I keep a copy in /work/best_final.

```python
import shutil
W_E2 = Ws['E2']
print('phase-wise |da| of E2 (arm joints mean / p99 of per-step max) and gripper a7 change:')
for env, O, h in [('train', O_tr, h1tr), ('target', O_tg, h1tg)]:
    A1 = act(W_E2, O); d_ = A1 - A0[env]; g_ = h[:,:,125]; rest = O[:,20:21,2]
    lifted = O[:,:,2] > rest + 0.01; lifted[:, :20] = False
    ph = {'approach': (g_ < -0.9), 'gate transition': (np.abs(g_) <= 0.9), 'carry (lifted, gate>0.9)': lifted & (g_ > 0.9),
          'gate on, cube on table': (g_ > 0.9) & ~lifted}
    for k_ in ph: ph[k_][:, :20] = False
    out_ = []
    for k_, m_ in ph.items():
        dd = np.abs(d_[m_][:, :7])
        out_.append(f'{k_}: n {m_.sum()} mean {dd.mean():.4f} p99 {np.percentile(dd.max(1),99):.4f}')
    print(f' {env}: ' + ' | '.join(out_) + f' | max|da7| {np.abs(d_[:,:,7]).max():.1e}')
    print(f'   lifted states with gate<0.9: {np.mean(g_[lifted] < 0.9):.4f}, gate<0: {np.mean(g_[lifted] < 0):.4f}')
# re-save the submitted edit (identical to best_2): grasp-mode-gated extra-load feedforward, scale s_fac
W2_new = load_original('W2').copy(); b2_new = load_original('b2').copy()
ff = dA * s_fac
W2_new[:7, 125] += ff/2; b2_new[:7] += ff/2
assert np.array_equal(W2_new, np.load('/work/best_2/W2.npy')) and np.array_equal(b2_new, np.load('/work/best_2/b2.npy'))
save_edit('W2', W2_new); save_edit('b2', b2_new)
os.makedirs('/work/best_final', exist_ok=True)
for nm_ in ['W2','b2']: shutil.copy(f'/work/edited/{nm_}.npy', f'/work/best_final/{nm_}.npy')
with open('/work/notes.md','a') as f_: f_.write('\n- run 56: dA re-derived independently (joint-dynamics model, R2~1): Jz.dA 0.0692 [0.0678,0.0707] = stored 0.0689.\n- run 57: phase check of E2 and re-save of E2 (identical to best_2) -> /work/edited and /work/best_final. FINAL CHOICE: E2.\n')
print('edited:', edited(), '| ff on joints:', ff.round(4))
```