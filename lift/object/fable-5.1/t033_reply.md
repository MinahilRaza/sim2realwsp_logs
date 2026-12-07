HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's posture-defined hold set point is lowered by the wider/asymmetric finger readings, the bigger cube hangs lower in the fingers, and the heavier payload adds steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube because the descent carries a lateral offset along the finger axis that the 8 cm opening no longer tolerates for a 4.9 cm rotated cube.

The candidate is saved and reproduces exactly; notes and a backup are written. Two robustness questions remain for the perceive-lower part: (1) the posture shift uses the min-norm Jacobian direction (mostly joints 2 and 4), whereas the policy's own lift path may use a different joint combination — I will derive the posture-vs-height direction from the recorded lift phases (regression of joint angles on eef z) and check that the hover lift boost and the approach side effects are similar under that direction, i.e. that the effect is not an artefact of one chosen direction; (2) as a fundamentally different alternative, I will quantify an output-gain fix (scaling the arm rows of W2/b2 by 1.5 — "act more strongly against the heavier payload") with the same quasi-static model and per-phase report, to compare both approaches with numbers.

```python
# (1) data-derived posture/height direction from lift phases in training
dq_l=[]; dz_l=[]
for i in np.where(succ_tr)[0]:
    t = dtr.t[i]; 
    if pd.isna(t): continue
    t=int(t); s,e = t+5, min(t+45,499)
    dq_l.append(otr[i,s:e,10:17]-otr[i,s,10:17]); dz_l.append(otr[i,s:e,47]-otr[i,s,47])
dq_l=np.concatenate(dq_l); dz_l=np.concatenate(dz_l)
dirn = (dq_l*dz_l[:,None]).sum(0)/(dz_l**2).sum()   # rad per m of eef z along the policy's lift path
print('lift-path direction (rad/m):', dirn.round(2), '\nJ+ vertical:            ', Jp[:,2].round(2))
Jp_alt = Jp.copy(); Jp_alt[:,2] = dirn
def perceive_lower_dir(Wd_in, dz_shift, direction):
    global Jp
    saved = Jp.copy(); Jp = Jp.copy(); Jp[:,2] = direction
    out = perceive_lower(Wd_in, dz_shift); Jp = saved; return out
cand_alt = perceive_lower_dir(build(1.258), -0.010, dirn)
for n,O in sets2.items():
    A1 = base2[n]; A2 = act_w(cand,O); A3 = act_w(cand_alt,O)
    print('  %-16s |da| cand %.4f alt %.4f | vz orig %.5f cand %.5f alt %.5f | a7 orig %+.3f cand %+.3f alt %+.3f' % (n, np.abs(A2-A1).mean(), np.abs(A3-A1).mean(), vz(A1).mean(), vz(A2).mean(), vz(A3).mean(), A1[:,7].mean(), A2[:,7].mean(), A3[:,7].mean()))
# (2) alternative: output gain on arm rows
def out_gain(g):
    out = dict(W); out['W2'] = W['W2'].copy(); out['b2'] = W['b2'].copy(); out['W2'][:7] *= g; out['b2'][:7] *= g; return out
for g in [1.5, 2.0]:
    Wg = out_gain(g)
    ptg = predict_hover(Wg, otg, held_eps, htg.cubez.values)
    print('output gain x%.1f: predicted target hover cube z mean %.4f min %.4f ; eps 1,10,15:' % (g, ptg.mean(), ptg.min()), np.round([ptg[list(held_eps).index(e)] for e in [1,10,15]],4))
    for n in ['train approach','onset','target hover']:
        A1=base2[n]; A2=act_w(Wg,sets2[n]); print('    %-15s |da|=%.3f sat frac %.2f->%.2f' % (n, np.abs(A2-A1).mean(), (np.abs(A1[:,:7])>0.99).mean(), (np.abs(A2[:,:7])>0.99).mean()))
```