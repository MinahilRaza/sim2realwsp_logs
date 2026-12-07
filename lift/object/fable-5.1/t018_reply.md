HYPOTHESIS: the target cube is ~17-20% larger and heavier; when held, the finger readings are wider AND asymmetric (finger 2 ≈0.45 cm more open than finger 1, vs ≈0.08 cm in training), and the network's response to this asymmetric (common-mode) finger direction was never trained — it reacts to it by suppressing the lift command — so the heavier cube hovers lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube due to uncorrected lateral error along the finger axis.

The data now explain the odd finger-wise sensitivities: in training the two finger positions are always mirror images (hold asymmetry −0.0008±0.0012 m), so only the antisymmetric input direction (the opening) was ever exercised and the common-mode weights W0[:,56]+W0[:,57] are effectively untrained; in the target the hold asymmetry is −0.0045±0.0021 m (≈0.5 normalised units of common mode), which the network answers with less lift. This suggests a principled edit: project the finger-position (and finger-velocity) input weights onto their antisymmetric part so the network reads only the opening — this leaves every symmetric input unchanged (identical output on all training-like states) and removes the untrained common-mode response — optionally combined with an opening remap for the bigger cube. I will implement the antisymmetrisation and check offline that (a) approach and training-hover actions are essentially unchanged, (b) the target hover lift command rises (toward the ~0.0006-0.0008 seen with symmetric substitutions), and then test adding the opening remap on top.

```python
def antisym_fingers(W0n):
    W0n = W0n.copy()
    for (i,j) in [(56,57),(58,59)]:
        d = (W0n[:,i] - W0n[:,j])/2
        W0n[:,i] = d; W0n[:,j] = -d
    return W0n
print('common-mode vs antisym weight norms (orig): qpos |w56+w57|=%.2f |w56-w57|=%.2f ; qvel |w58+w59|=%.2f |w58-w59|=%.2f' % (
    np.linalg.norm(W0o[:,56]+W0o[:,57]), np.linalg.norm(W0o[:,56]-W0o[:,57]), np.linalg.norm(W0o[:,58]+W0o[:,59]), np.linalg.norm(W0o[:,58]-W0o[:,59])))
# common-mode input stats
X_tr = normalize(O_hover_tr); X_tg = normalize(O_hover_tg); X_ap = normalize(appr_tr)
print('common-mode x56+x57: train hover %.3f+-%.3f | target hover %.3f+-%.3f | approach %.3f+-%.3f' % (
    (X_tr[:,56]+X_tr[:,57]).mean(), (X_tr[:,56]+X_tr[:,57]).std(), (X_tg[:,56]+X_tg[:,57]).mean(), (X_tg[:,56]+X_tg[:,57]).std(), (X_ap[:,56]+X_ap[:,57]).mean(), (X_ap[:,56]+X_ap[:,57]).std()))
W0_A = antisym_fingers(W0o); Wd_A = with_edit(W0_A, load_original('b0'))
print('--- Edit A: antisymmetrised finger inputs ---')
for n,O in sets.items():
    A2 = act_w(Wd_A,O); A1 = base[n]
    print('  %-16s mean|da|=%.4f max|da|=%.3f  vz %.5f->%.5f  a7 %+.3f->%+.3f' % (n, np.abs(A2-A1).mean(), np.abs(A2-A1).max(), vz(A1).mean(), vz(A2).mean(), A1[:,7].mean(), A2[:,7].mean()))
v_eps = [vz(act_w(Wd_A, otg[i,-100:,:])).mean() for i in held_eps]
print('  target hover vz per ep:', np.round(v_eps,5))
print('  eps 10,15 (failures):', np.round([vz(act_w(Wd_A, otg[i,-100:,:])).mean() for i in [10,15]],5), ' orig:', np.round([vz(act(otg[i,-100:,:])).mean() for i in [10,15]],5))
```