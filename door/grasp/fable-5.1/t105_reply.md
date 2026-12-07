HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and the eef reaching the lever; the policy's gripper command oscillates in sign during its own opening window, so a decisive "open" readout from the network's open-window detector units (136 and 250) restores the margin while leaving the arm in distribution.

The far-silent units (173, 63) are silent only on average — their wide spread would add random opening commands during the approach (far open-fraction 0.18→0.4–0.5), which is exactly the out-of-distribution exposure I want to avoid; the 136+250 pair instead has a strictly non-negative Δ in the far phase (q10 +0.05), preserves the pre-open window (0.20→0.23 open) and the turning median, and gives the firm hold in pull/done. I will tune the ratio toward 136 to keep the initial close only moderately faster (far Δ ≈ +0.3–0.4) and verify two remaining things before saving: (i) how the arm pathway reacts, in the opening window, to fingers being somewhat more open than usual (if it slows the descent, that is benign); and (ii) whether the "approach-hover" failure (ep9 train: eef stuck at 4 cm with closed fingers, a7 ≥ 0 for 300 steps) is a deadlock between gripper servo and arm that opening the fingers would release — I test this by counterfactually opening the fingers in those hover observations and looking at the arm actions.

```python
# (i) arm sensitivity in the opening window to fingers 1 cm more open and moving
m = ph_tr['open'] & (x[:, 60] * np.sqrt(NORM['obs_var'][60] + NORM['epsilon']) + NORM['obs_mean'][60] < 0.03)  # rough: fingers not yet open
ob = otr.reshape(-1, 64)[m]; ob_cf = ob.copy(); ob_cf[:, 60] += 0.01; ob_cf[:, 61] -= 0.01; ob_cf[:, 62] = 0.05; ob_cf[:, 63] = -0.05
a_o = policy_act(W, ob); a_c = policy_act(W, ob_cf)
print('open window (fingers<0.03) n', len(ob), ' arm |da| per joint', np.abs(a_c[:, :7] - a_o[:, :7]).mean(0).round(2), ' natural std', a_o[:, :7].std(0).round(2), ' mean da', (a_c[:, :7] - a_o[:, :7]).mean(0).round(2), ' da7', (a_c[:, 7] - a_o[:, 7]).mean().round(2))
# (ii) ep9 train hover: print state and counterfactual arm actions with fingers opened
e = 9; o9 = otr[e]; d9 = np.linalg.norm(o9[:, 10:13], axis=-1)
print('ep9 train: t, d, finger0, a7, a[:7] at hover steps')
for t in [60, 100, 150, 200, 300, 400]:
    print(f' t{t} d {d9[t]:.3f} g0 {o9[t,60]:.4f} h2e {o9[t,10:13].round(3)} a7 {atr[e][t,7]:+.2f} arm {atr[e][t,:7].round(2)}')
ob = o9[60:400]; ob_cf = ob.copy(); ob_cf[:, 60] = 0.03; ob_cf[:, 61] = -0.03
a_o = policy_act(W, ob); a_c = policy_act(W, ob_cf)
print('ep9 hover: mean arm action orig', a_o[:, :7].mean(0).round(2), ' with fingers open', a_c[:, :7].mean(0).round(2), ' a7 orig', a_o[:, 7].mean().round(2), '-> cf', a_c[:, 7].mean().round(2))
# compare: what does the policy do in normal episodes at contact (d~0.035, fingers 0.03): mean arm action
mm = (d_all > 0.03) & (d_all < 0.045) & (gq0 > 0.025) & (gq0 < 0.036) & (fld(otr, 'handle_qpos')[..., 0] < 0.3)
print('normal contact states (d 0.03-0.045, fingers 0.025-0.036, handle<0.3) n', mm.sum(), ' mean arm action', atr[mm][:, :7].mean(0).round(2))
# also target ep9 hover (t 100-340)
o9t = otg[9]; d9t = np.linalg.norm(o9t[:, 10:13], axis=-1)
print('target ep9 hover: d range', d9t[100:340].min().round(3), d9t[100:340].max().round(3), ' finger0 mean', o9t[100:340, 60].mean().round(4), ' a7 mean', atg[9][100:340, 7].mean().round(2))
```