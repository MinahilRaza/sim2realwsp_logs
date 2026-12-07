HYPOTHESIS: The policy reads the gripper's state almost entirely from finger 1; with the target's weak fingers, finger 0 (the one that meets and carries the handle) behaves differently from finger 1: on entry it stalls against the handle while finger 1 opens, so the policy thinks the gripper is open and jams the arm forward; in the pull it is forced fully open while finger 1 closes on nothing, so the policy thinks the grasp is empty and pulls 20-30% less.

The detector unit behaves as designed: it stays at essentially zero for lags up to 1.6 mm (the ordinary training range), switches on between 3 and 5 mm before the handle is turned, and is off once the handle is turned or when finger 0 leads finger 1 as in the hold. The injected hidden shift is large (norm 15 against a typical pre-activation spread of 2) because it represents a 3 cm change of both finger readings, so I must verify that it reproduces the network's own response and does not produce wild actions. I will now compare three things on the recorded stuck states of target episodes 5, 7, 9, 14 and training episodes 9, 11, 56: the base policy, the idealised observation-level counterfactual (both fingers read less open in proportion to the gate, on top of the re-read weights), and the edited weights. I will also measure the action changes over all recorded data, split by whether the gate is on, in both environments.

```python
def ideal_obs(S, Wgate, c=CRED):
    g = gate_val(Wgate, S)
    S2 = S.copy(); S2[:,60] = np.maximum(S[:,60]-c*g, 0.0); S2[:,61] = np.minimum(S[:,61]+c*g, 0.0)
    return S2
def cmp_states(name, S):
    b = a_out(W,S); wb = a_out(WB,S); ideal = a_out(WB, ideal_obs(S,WC)); ed = a_out(WC,S); g = gate_val(WC,S)
    print(f'{name:26s} n={len(S):3d} gate {g.mean():.2f} | adv: base {1000*adv_rate(b).mean():+6.1f} reread {1000*adv_rate(wb).mean():+6.1f} ideal {1000*adv_rate(ideal).mean():+6.1f} EDIT {1000*adv_rate(ed).mean():+6.1f} | a7: base {b[:,7].mean():+.2f} ideal {ideal[:,7].mean():+.2f} EDIT {ed[:,7].mean():+.2f} | EDIT arm mean {np.clip(ed[:,:7],-1,1).mean(0).round(2)}')
cmp_states('target ep5 t44-60', Go[5,44:61]); cmp_states('target ep5 t60-150', Go[5,60:150]); cmp_states('target ep5 t150-499', Go[5,150:])
cmp_states('target ep14 t48-60', Go[14,48:61]); cmp_states('target ep14 t60-112', Go[14,60:112])
cmp_states('target ep7 t34-60', Go[7,34:61]); cmp_states('target ep7 t60-100', Go[7,60:100])
cmp_states('target ep9 t31-60', Go[9,31:61]); cmp_states('target ep9 t60-350', Go[9,60:350])
cmp_states('target ep16 t38-60', Go[16,38:61]); cmp_states('target ep6 t41-59', Go[6,41:60])
cmp_states('train ep9 t31-115', To[9,31:116]); cmp_states('train ep11 t53-128', To[11,53:129]); cmp_states('train ep56 t36-62', To[56,36:63]); cmp_states('train ep53 t34-66', To[53,34:67])
cmp_states('train ep5 t44-58 (ok)', To[5,44:59]); cmp_states('train ep14 t48-60 (ok)', To[14,48:61])
# global change statistics, relative to the re-read-only weights and to the original
for name,O in [('train',To),('target',Go)]:
    S = O.reshape(-1,64); g = gate_val(WC,S)
    a0 = np.clip(a_out(W,S),-1,1); a1 = np.clip(a_out(WB,S),-1,1); a2 = np.clip(a_out(WC,S),-1,1)
    off = g<0.05
    print(f'{name}: gate<0.05 in {100*off.mean():.2f}% of steps; there max|EDIT - reread| = {np.abs(a2-a1)[off].max():.3f}, mean {np.abs(a2-a1)[off].mean():.4f}; gate>0.5 in {100*(g>0.5).mean():.2f}% (episodes: {int((g.reshape(O.shape[0],500)>0.5).any(1).sum())}/{O.shape[0]}); mean|EDIT - original| all steps {np.abs(a2-a0).mean():.4f}')
```