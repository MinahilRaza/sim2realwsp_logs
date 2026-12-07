HYPOTHESIS: The policy relies on finger force to finish opening while its fingertip is already touching the handle; the target gripper is too weak for that, so finger 0 stalls under the arm's forward push while the policy, reading finger 1 as open, keeps pushing, and later it under-commands the pull because the hold reading looks like an empty gripper.

Two things came out of this run. First, the free-space extrapolation is less accurate than I assumed: for the original policy after release it misses the recorded positions by 10-17 mm sideways and along the handle, so it can show gross differences but not fine placement, and I will weight it accordingly. Second, it still points to a real cost of the saved design: after a pinned finger releases by itself, the relief stays on for the roughly ten steps the finger needs to catch up, adding a 1.5-2.7 cm back-off and 15-20 steps of delay, with the gripper drifting further along the handle than in the recording (which already entered at +15.6 mm in ep9, near the largest value ever seen inside the gripper). That argues for the refinement I set aside: make the relief act only while finger 0 is behind and not moving, so the condition is a held finger and not just a late one. The relay can combine a third detector for this (finger-0 opening speed above 0.03 m/s, against a free speed of 0.05 and stuck values mostly under 0.015). The arm would then stop pushing only while the finger is actually held and resume as soon as it slides. I will build this variant, check the gates on all recorded lag states, and compare both variants in a version of the rough model that includes re-contact, so a finger that is pushed on again can stall again. Nothing is saved in this step.

```python
def build_Q3(Wo, s=0.29, kappa=2.5, DXm=0.033, da7=-1.5, cgate=4.0, comp_f1=-0.025, v_thr=0.03, v_w=0.006, verbose=True):
    Wn, info = build_Q(Wo, s=s, kappa=kappa, DXm=DXm, da7=da7, cgate=cgate, comp_f1=comp_f1, verbose=False)
    Wre = reread_weights(Wo, s)
    x_, pre0_, h0_, pre1_, h1_, out_ = policy_forward(Wre, Sall5)
    imp0 = np.linalg.norm(Wre['W1'], axis=0) * h0_.std(0)
    cand0 = [int(j) for j in np.argsort(imp0) if j not in (info['UA'], info['UB'])]
    UV = cand0[0]
    if verbose: print('UV = %d (importance %.4f; median %.4f)' % (UV, imp0[UV], np.median(imp0)))
    m62 = NORM['obs_mean'][62]; s62 = np.sqrt(NORM['obs_var'][62] + float(NORM['epsilon']))
    # free unit UV: fold its mean contribution into b1 (all rows; relay row is overwritten below)
    Wn['b1'] = Wn['b1'] + Wre['W1'][:, UV] * h0_[:, UV].mean()
    Wn['W1'][:, UV] = 0.0
    Wn['W0'][UV, :] = 0.0
    Wn['W0'][UV, 62] = s62 / v_w
    Wn['b0'][UV] = (m62 - v_thr) / v_w
    # relay: on iff A on, B off, V off
    UC = info['UC']
    Wn['W1'][UC, :] = 0.0
    Wn['W1'][UC, info['UA']] = cgate; Wn['W1'][UC, info['UB']] = -cgate; Wn['W1'][UC, UV] = -cgate
    Wn['b1'][UC] = -2 * cgate
    info = dict(info); info['UV'] = UV
    return Wn, info
WQ3, infoQ3 = build_Q3(WORIG_)
print('obs 62 (finger-0 velocity) normalisation: mean %.4f std %.4f' % (NORM['obs_mean'][62], np.sqrt(NORM['obs_var'][62] + float(NORM['epsilon']))))
def gates_Q3(Wd, S, info):
    x_, pre0_, h0_, pre1_, h1_, out_ = policy_forward(Wd, S)
    return 0.5 * (1 + h0_[:, info['UA']]), 0.5 * (1 + h0_[:, info['UB']]), 0.5 * (1 + h0_[:, info['UV']]), 0.5 * (1 + h1_[:, info['UC']])
print('\nper jam set: Q (saved) cmd | Q3 cmd | Q3 gates A B V C | finger-0 speed q50 q90 (m/s)')
for k_, S in sets_.items():
    aq = a_out(Wsaved, S); a3 = a_out(WQ3, S); gA, gB, gV, gC = gates_Q3(WQ3, S, infoQ3)
    print('  %-16s %s %+.2f | %s %+.2f | %.2f %.2f %.2f %.2f | %.3f %.3f' % (k_, local_disp(aq).mean(0).round(0), aq[:, 7].mean(), local_disp(a3).mean(0).round(0), a3[:, 7].mean(), gA.mean(), gB.mean(), gV.mean(), gC.mean(), np.quantile(S[:, 62], .5), np.quantile(S[:, 62], .9)))
# all recorded states: where is V on, and does it ever matter outside lag states
for nm, O in [('TRAIN', Otr), ('TARGET', Otg)]:
    S = O.reshape(-1, 64); gA, gB, gV, gC = [g.reshape(O.shape[0], 500) for g in gates_Q3(WQ3, S, infoQ3)]
    gAq, gBq, gCq = [g.reshape(O.shape[0], 500) for g in gates_Q(Wsaved, S, infoQ2)]
    a3 = a_out(WQ3, S); ar = a_out(WRE_, S)
    off = ((gC < 0.02) & (gB < 0.02)).ravel()
    print('%s: relay on (>0.5): Q %d states, Q3 %d states ; states where Q relay on but Q3 off (finger moving): %d ; relay-off deviation of Q3 from reread-only: mean %.4f max %.3f ; relay>0.5 by phase: %s' % (nm, (gCq > 0.5).sum(), (gC > 0.5).sum(), ((gCq > 0.5) & (gC < 0.5)).sum(), np.linalg.norm(a3[off] - ar[off], axis=1).mean(), np.linalg.norm(a3[off] - ar[off], axis=1).max(), {k: int((gC[m] > 0.5).sum()) for k, m in phase_masks(O).items()}))
```