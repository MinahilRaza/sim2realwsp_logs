HYPOTHESIS: The target gripper is weak (finger speed capped near 0.05 m/s versus 0.157 in training), so finger 0 cannot open while its tip overlaps the handle in depth; the policy reads opening almost only from finger 1, believes the gripper is open and keeps pushing, and later under-commands the pull.

The strength sweep explains the weak spots. In target ep14 and training ep11 finger 0 is stuck almost open (0.033-0.034, lag only 5-6 mm, just short of the roughly 0.035 needed for the handle to enter), so the detector is only partly on (0.66-0.88). In addition, the saved fixed injection under-delivers compared with its own design target: actually feeding 2.5 cm less-open readings gives retreat in both sets (+8.4 and +14.9 mm/step), while the injection gives -9.7 and -21.2. Feeding fully closed readings (4 cm) gives a decisive retreat everywhere (+25 to +42). So a cleaner, stronger definition is available: during a lag, inject the network's own response to "gripper reads closed". Before rebuilding, I need to know whether the handle-angle term in the detector is protecting anything real, since it weakens detection in exactly these marginal cases. I will list every recorded state with a lag above 3 mm and the handle turned more than 0.15 rad, by episode and phase, and compute the 4 cm injection vector to compare with the saved one. If such states only occur in stall situations, never in a healthy grasp, the handle term can be relaxed.

```python
# where does lag>3mm coincide with handle turned? (does the handle gate protect anything?)
for nm, O, succ_, HL in [('TRAIN', Otr, succ_tr, HLt), ('TARGET', Otg, succ_tg, HLg)]:
    lag_ = -(O[:, :, 60] + O[:, :, 61]); hq_ = O[:, :, 13]; hg_ = O[:, :, 6]
    print(nm, 'states with lag>3mm by handle angle bin:')
    for lo_, hi_ in [(-1, 0.15), (0.15, 0.3), (0.3, 0.6), (0.6, 1.2), (1.2, 2)]:
        m = (lag_ > 0.003) & (hq_ >= lo_) & (hq_ < hi_)
        eps_ = np.unique(np.where(m)[0])
        desc = []
        for e in eps_:
            idx = np.where(m[e])[0]
            desc.append('ep%d%s[n%d t%d-%d lagmax%.1f f0 %.3f f1 %.3f hinge %.2f]' % (e, 'S' if succ_[e] else 'F', len(idx), idx[0], idx[-1], 1000 * lag_[e, idx].max(), O[e, idx, 60].mean(), O[e, idx, 61].mean(), hg_[e, idx].max()))
        print('  hq[%.2f,%.2f): n=%d ' % (lo_, hi_, m.sum()), ' '.join(desc[:14]))
# v for c = 4 cm vs saved
REF = ref_entry(Otr)
print('ref states', REF.shape)
def shift_vec(Wd, S, c_):
    S2 = S.copy(); S2[:, 60] = np.maximum(S[:, 60] - c_, 0.0); S2[:, 61] = np.minimum(S[:, 61] + c_, 0.0)
    dh0 = (h0_of(Wd, S2) - h0_of(Wd, S)).mean(0); dh0[61] = 0.0
    return Wd['W1'] @ dh0
v_saved = 2 * WFULL_['W1'][:, 61]
for c_ in [0.015, 0.025, 0.04]:
    vv = shift_vec(WRE, REF, c_)
    print('c=%.3f: |v| %.3f cos with saved %.4f ratio of norms %.3f' % (c_, np.linalg.norm(vv), vv @ v_saved / np.linalg.norm(vv) / np.linalg.norm(v_saved), np.linalg.norm(vv) / np.linalg.norm(v_saved)))
print('REF finger stats: f0 mean %.4f f1 mean %.4f' % (REF[:, 60].mean(), REF[:, 61].mean()))
```