HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy under-reaches towards the cube laterally and forward by a fixed fraction, so far-side cubes are met with a finger on or beside them and near cubes are pinched behind the grip site; the heavy cube turns these into jams, stalls and pivot-out drops, and held cubes also sag under the extra load.

The rule table shows a workable middle: rule C (38 units with a lateral share above 0.002 and a lift share smaller than their lateral share) carries 61% of the lateral effect with a net lift share of -0.01, and these units sit in their linear range (median pre-activation 0.36, about 0.2 added per 10 mm of extra perceived offset). Rule D (53 units) carries 75% with a net lift share of +0.04. Stricter rules carry too little, looser ones start to include lift-relevant units. I will now build the selective edit for rules C and D at an effective factor of 1.4 and run the full set of checks on recorded states: lateral equilibrium for far-side and near-side cubes, pre-lift lift command (all, far-side, extreme), the gripper closing trigger during the approach, the vertical joints during the approach, steady and early hold actions, the lateral drive while a far-side cube is in the hand (it must still point towards the preferred position so the held position stays stable), and the episode 6 stall states. I will keep the variant that shifts the equilibrium as intended with the smallest side effects.

```python
def closing_trigger_step(Wn, O, e, t0=40):
    a = np.clip(act_raw(Wn, O[e]), -1, 1)[:, 7] > 0
    for t in range(t0, 497):
        if a[t] and a[t + 1] and a[t + 2]:
            return t
    return -1

# in-hand states for far-side cubes: fingers closed on the cube, cube y still > +10 mm (pre-lift and first steps of lift)
def inhand_far(O, attempts):
    first = attempts.groupby('ep').first(); S = []
    for e in first.index:
        if O[e, 0, 1] < 0.015: continue
        t = int(first.t[e])
        seg = O[e, t - 6:t + 4]
        op = seg[:, 56] - seg[:, 57]
        S.append(seg[(op < 0.058) & (seg[:, 1] > 0.010)])
    return np.concatenate(S)
IH = inhand_far(To, aT)
print('in-hand far-side states: n %d, mean cube y %.1f mm, mean g2c y %.1f mm' % (len(IH), IH[:, 1].mean()*1000, IH[:, 8].mean()*1000))
Jy_h = np.mean([jac(s[10:17])[1] for s in IH[:40]], axis=0)
def lat_drive_h(Wd, S):
    a = np.clip(act_raw(Wd, S), -1, 1)[:, :7]
    return ((a * ss_gain * Jy_h).sum(axis=1) * 1000).mean()

appr_mask = np.zeros(To.shape[:2], dtype=bool); appr_mask[:, 5:70] = True
APP = To[appr_mask][::7]
g_eff = 1.4
cands = {'orig': W, 'full remap g=1.4': remap_weights(W, *cube_remap(gy=g_eff))}
for k in ['C', 'D']:
    fk_ = lat_share[sets[k]].sum()
    cands[f'selective {k} (n={len(sets[k])}, unit factor {1 + (g_eff - 1) / fk_:.2f})'] = selective_y_edit(W, sets[k], 1 + (g_eff - 1) / fk_)

farm = To[PLe, 0, 1] > 0.015; vfar = To[PLe, 0, 1] > 0.025
aO_app = np.clip(act_raw(W, APP), -1, 1); aO_hold = np.clip(act_raw(W, HT), -1, 1); aO_eh = np.clip(act_raw(W, EH), -1, 1)
tc_o = np.array([closing_trigger_step(W, To, e) for e in range(100)])
for name, Wn in cands.items():
    ef, en = eq_offset(Wn, far), eq_offset(Wn, near)
    a = np.clip(act_raw(Wn, PL), -1, 1)
    a6 = np.clip(act_raw(Wn, S6), -1, 1).mean(axis=0)
    aa = np.clip(act_raw(Wn, APP), -1, 1); ah = np.clip(act_raw(Wn, HT), -1, 1); aeh = np.clip(act_raw(Wn, EH), -1, 1)
    tcn = np.array([closing_trigger_step(Wn, To, e) for e in range(100)])
    print(f'\n{name}')
    print(f'  lateral equilibrium shift: far-side {ef*1000:+.1f} mm (target +8.8), near-side {en*1000:+.1f} mm (target -1.7)')
    print(f'  pre-lift a1: all {a[:,1].mean():+.3f} | far-side {a[farm,1].mean():+.3f} | cube y>25mm {a[vfar,1].mean():+.3f} | a7>0 {(a[:,7]>0).mean():.3f} | ep 6 stall a1 {a6[1]:+.3f} a7 {a6[7]:+.3f}')
    print(f'  approach states: mean |change| a1 {np.abs(aa[:,1]-aO_app[:,1]).mean():.4f} a3 {np.abs(aa[:,3]-aO_app[:,3]).mean():.4f} a5 {np.abs(aa[:,5]-aO_app[:,5]).mean():.4f} a7 {np.abs(aa[:,7]-aO_app[:,7]).mean():.4f} | closing trigger step on recorded states: mean shift {np.mean(tcn - tc_o):+.2f}, max |shift| {np.abs(tcn - tc_o).max()}')
    print(f'  steady hold: change in mean a1 {(ah-aO_hold)[:,1].mean():+.4f} a3 {(ah-aO_hold)[:,3].mean():+.4f} a5 {(ah-aO_hold)[:,5].mean():+.4f} a7>0 {(ah[:,7]>0).mean():.3f} (orig {(aO_hold[:,7]>0).mean():.3f}) | early hold: a1 {(aeh-aO_eh)[:,1].mean():+.4f} a7>0 {(aeh[:,7]>0).mean():.3f} (orig {(aO_eh[:,7]>0).mean():.3f})')
    print(f'  in-hand far-side lateral drive {lat_drive_h(Wn, IH):+.3f} mm/step (negative = towards preferred position)')
```