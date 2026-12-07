HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's posture-defined hold set point is lowered by the wider/asymmetric finger readings, the bigger cube hangs lower in the fingers, and the heavier payload adds steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube because the descent carries a lateral offset along the finger axis that the 8 cm opening no longer tolerates for a 4.9 cm rotated cube.

Under the quasi-static model, A+B with a 1 cm perceive-lower shift brings the predicted target hover distribution back to the training one (mean 0.864 m, lowest episode 0.852 m vs 0.837 now; eps 1/10/15 → 0.852-0.855 m), while training hovers would rise ~1 cm (mean 0.875 m, one episode at 0.90 m, which was already the highest). Before saving, I run a full per-phase comparison of the candidate (A+B+D −1 cm) against the original on every recorded step of all 120 episodes — early swing, approach, closing, lift, hover — reporting mean/max action changes and the vertical/gripper commands, and I check the policy's gripper and lateral commands at hover states shifted 1-2 cm higher (where the training policy will now operate) for sanity. Small changes in early/approach/closing phases and sensible commands at the higher hover states would clear the candidate for saving.

```python
cand = perceive_lower(build(1.258), -0.010)
def phase_report(Wd, o, a, idxs, dtab, label):
    ph = {'early':[], 'approach':[], 'closing':[], 'lift':[], 'hover':[]}
    for i in idxs:
        t = dtab.t[i]; t = 85 if pd.isna(t) else int(t)
        segs = {'early':(0,20), 'approach':(20,max(21,t-5)), 'closing':(max(0,t-5),min(499,t+10)), 'lift':(min(499,t+10),min(499,t+40)), 'hover':(min(499,t+40),500)}
        for p,(s,e) in segs.items():
            if e<=s: continue
            O = o[i,s:e]; A1 = a[i,s:e]; A1p = act(O); A2 = act_w(Wd,O)
            ph[p].append(np.concatenate([np.abs(A2-A1p).mean(1,keepdims=True), vz(A1p)[:,None], vz(A2)[:,None], A1p[:,7:8], A2[:,7:8], np.abs(A2-A1p).max(1,keepdims=True)],1))
    print('== %s ==' % label)
    for p,v in ph.items():
        v = np.concatenate(v); print('  %-9s n=%5d mean|da|=%.4f max|da|=%.3f  vz %.5f->%.5f  a7 %+.3f->%+.3f  release %.2f->%.2f' % (
            p, len(v), v[:,0].mean(), v[:,5].max(), v[:,1].mean(), v[:,2].mean(), v[:,3].mean(), v[:,4].mean(), (v[:,3]<0).mean(), (v[:,4]<0).mean()))
phase_report(cand, otr, atr, range(100), dtr, 'TRAIN rollouts, candidate A+B+D(-1cm)')
phase_report(cand, otg, atg, range(20), dtg, 'TARGET rollouts, candidate A+B+D(-1cm)')
# sanity at higher hover states (where training policy will now sit): shift training hover states up 1-2 cm, candidate policy commands
for d in [0.0, 0.01, 0.02]:
    O2 = shift_obs(O_hover_tr, d); A2 = act_w(cand, O2)
    print('train hover shifted %+.2f: vz %.5f  a7 %+.3f  release %.2f  vxy (%+.5f,%+.5f)  mean|a[:7]| %.3f' % (d, vz(A2).mean(), A2[:,7].mean(), (A2[:,7]<0).mean(), *vxy(A2).mean(0), np.abs(A2[:,:7]).mean()))
```