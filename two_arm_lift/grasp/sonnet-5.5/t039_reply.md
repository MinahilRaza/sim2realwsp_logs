HYPOTHESIS: Robot0's gripper is force-limited in the target environment (fingers about 1.8x slower). The policy uses robot0's finger velocity in two ways:
- as a state-like "gripper busy, hold the arm" gate during closing, which the slower fingers under-drive, so robot0 lifts before clamping;
- as an integrating drive on robot0's joint 3 during opening, which the slower fingers already reproduce correctly.

The per-unit patching shows both effects of A are nearly additive across first-layer units (unit sums -0.493 vs total -0.495 for the lift gate; -0.529 vs -0.492 for joint 3). The two pathways only partly share units (correlation of per-unit effects 0.29). Some units mainly carry the lift gate (162, 26, 210, 69, 11, 187, 191), some mainly the joint-3 opening drive (9, 146, 206, 171, 5), and a few carry both (22, 18, 180, 114, 52). So a pathway-selective recalibration is possible. I will fix the criterion in advance, without tuning: rescale robot0's finger-velocity weights by the physical k = 1.8 only in units whose lift-gating contribution is negative and larger in magnitude than their joint-3 opening contribution. Then I will measure, for this candidate A_sel:
- how much of A's lift gating it keeps (late-closing L0, compared with the training reference -0.04);
- how much of the joint-3 drift it removes;
- its effect on all phases in both environments.

```python
G = np.where((eff_lift < 0) & (np.abs(eff_lift) > np.abs(eff_j3)))[0]
print('n units in G', len(G), ' lift effect covered (sum eff_lift over G / total) %.2f'%(eff_lift[G].sum()/eff_lift.sum()), ' joint3 effect covered %.2f'%(eff_j3[G].sum()/eff_j3.sum()))
def scale_inputs_units(Wd, cols, k, units):
    Wn={n:Wd[n].copy() for n in Wd}
    for c in cols:
        Wn['b0'][units] = Wn['b0'][units] + Wd['W0'][units,c]*(k-1)*m_all[c]/s_all[c]
        Wn['W0'][units,c] = Wd['W0'][units,c]*k
    return Wn
WS = scale_inputs_units(Worig,[67,68],1.8,G)
for nm,S,Wx in [('train orig',Ltr,Worig),('train A',Ltr,WA),('train Asel',Ltr,WS),('target orig',Ltg,Worig),('target A',Ltg,WA),('target Asel',Ltg,WS)]:
    l0=lift_intent(policy_act(Wx,S))[0]
    print(f'{nm:12s} late-closing L0 mean {l0.mean():+.2f} frac>0 {np.mean(l0>0):.2f}')
for nm,d,eps in [('train',tr,range(100)),('target',tg,range(20))]:
    do=joint_drift(Worig,d,eps); dS=joint_drift(WS,d,eps)
    print(nm,'Asel - orig joint displacement 0-25 mean', (dS-do).mean(0).round(3))
fzS=frozen_window_sums(tg,range(20),[('S',WS)]); print('target shift-failure windows pos (orig 1.90, A 0.78):', fzS[fzS.ep.isin([13,14,15,17,18,19])].pos_S.mean().round(2))
print('train', action_change(WS,tr,range(100))); print('target', action_change(WS,tg,range(20)))
```