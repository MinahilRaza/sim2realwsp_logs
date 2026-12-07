HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

V4 is the best balanced joint map so far: the true hand ends up 44 mm inward in the approach with only +2 to +3 mm normal and +4.8 mm vertical error (V3 had +7 mm), 38-47 mm inward in the turn, release, pull and hold phases, and command mismatch of 2.6-3.9 mm/step everywhere, close to the 3 mm/step floor. Now I need the comparison against fundamentally different fixes, with the same metric. I will build three alternatives: (T1) relabelling only the handle position inputs, with no joint or hand-position consistency; (S1) a constant steering vector added to the second-layer bias, equal to the mean first-layer activation difference between habitual and 45 mm displaced states; and (B2) a constant output bias equal to the mean action difference. For each I measure, on states where the hand is truly displaced 45 mm inward with all observations consistent, how far the commanded Cartesian motion and gripper command are from what the original policy commands at the habitual state, and the along-lever position where the edited policy's command matches the original's (the attractor shift, ideally -45 mm), per phase. I expect the input-side V4 edit to be clearly better; if a constant bias does equally well, the simpler edit would be preferable.

```python
Worig = {k: load_original(k) for k in NAMES}
# --- alternatives -------------------------------------------------------------
G_T1 = np.zeros((64, 3)); G_T1[3:6] = np.eye(3); G_T1[10:13] = np.eye(3)          # relabel handle only
W_T1 = build_from(G_T1, L4, c4)
W_V1 = build_from(G_V1, L4, c4); W_V3 = build_from(G_V3, L4, c4); W_V4 = build_from(G_V4, L4, c4)
# steering vectors from a pooled sample of near/turn/pull/hold states (habitual minus truly displaced)
pool = np.concatenate([SAMP[k][0][:300] for k in SAMP if not k.startswith('reach')]); pool_l = np.concatenate([SAMP[k][1][:300] for k in SAMP if not k.startswith('reach')])
pool_true = cf_obs(pool, -0.045 * pool_l)
_, _, h0_hab, _, _, out_hab = policy_forward(Worig, pool); _, _, h0_tru, _, _, out_tru = policy_forward(Worig, pool_true)
dh0 = (np.asarray(h0_hab) - np.asarray(h0_tru)).mean(0)
W_S1 = {k: Worig[k].copy() for k in NAMES}; W_S1['b1'] = Worig['b1'] + Worig['W1'] @ dh0
pre_out_hab = np.asarray(policy_forward(Worig, pool)[4]) @ Worig['W2'].T + Worig['b2']; pre_out_tru = np.asarray(policy_forward(Worig, pool_true)[4]) @ Worig['W2'].T + Worig['b2']
db2 = (pre_out_hab - pre_out_tru).mean(0)
W_B2 = {k: Worig[k].copy() for k in NAMES}; W_B2['b2'] = Worig['b2'] + db2
print("output-bias vector db2:", np.round(db2, 2))
ALT = {'orig': Worig, 'T1 handle relabel': W_T1, 'S1 steer b1': W_S1, 'B2 output bias': W_B2, 'V1': W_V1, 'V3': W_V3, 'V4': W_V4}
print(f"{'phase':34s} {'edit':18s}  mismatch(mm/step)  along-bias  normal  up   | grip diff (abs) | attractor shift s* (mm)")
tab_alt = {}
for tag, (O_, l_, n_) in SAMP.items():
    for nm_, Wd_ in ALT.items():
        r_ = equiv_test(Wd_, O_[:300], l_[:300], n_[:300])
        tab_alt[(tag, nm_)] = r_
        print(f"{tag:34s} {nm_:18s}  {r_['res']:6.1f}   n {r_['dn']:+5.1f} up {r_['dup']:+5.1f} | {r_['da7']:+.2f} ({r_['abs_da7']:.2f}) | s* {r_['sstar']:6.1f}")
```