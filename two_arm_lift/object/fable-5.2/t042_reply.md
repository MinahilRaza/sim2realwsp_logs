HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's timed, saturated shoulder descent then lands the open gripper on the rim or bar top before it is horizontally aligned and stalls there, and its absolute hold height leaves a thinner lift margin.

The kernel still holds all my tools and intermediate objects (`free_rollout`, `touchdown`, `d_n`, `W_A`, `W_B`, `W_AB`, `build_B`, `edit_shoulder_dir`, and so on), and no edit is saved yet. Since I lost the conversation, I do not remember the exact signatures or what `W_B` and `build_B` contain. This run prints the source of the key functions and summarises how `W_A`, `W_B` and `W_AB` differ from the original weights. That tells me exactly what components A and B currently are, so I can verify them before saving. Nothing here tests the hypothesis; it is bookkeeping to avoid rebuilding or mis-using existing code.

```python
import inspect
def src(name):
    try:
        s = inspect.getsource(globals()[name])
    except Exception as ex:
        s = f'<no source: {ex}>'
    print(f'===== {name} =====\n{s[:2600]}\n')
for n in ['edit_shoulder_dir','make_dir2','build_B','phi_of','td_summary']:
    src(n)
for nm in ['W_A','W_B','W_AB','W_orig']:
    Wx = globals()[nm]
    print(nm, type(Wx), (list(Wx.keys()) if isinstance(Wx, dict) else None))
    if isinstance(Wx, dict) and nm != 'W_orig':
        for k in Wx:
            dlt = Wx[k] - W_orig[k]
            if np.abs(dlt).max() > 0:
                nzr = np.where(np.abs(dlt).reshape(dlt.shape[0], -1).max(1) > 0)[0]
                print(f'   {k}: |delta| max {np.abs(dlt).max():.4f}, fro {np.linalg.norm(dlt):.4f}, rows changed {len(nzr)} {nzr[:12]}')
```