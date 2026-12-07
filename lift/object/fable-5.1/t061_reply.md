HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.4 cm constant bias along the finger axis, because its lateral command weights the arm's own absolute displacement more than the cube's; removing the absolute-y pull and the bias (edit L04, now saved) centres the descent and should avoid fingertip-on-cube collisions.

Training failures split into collisions/never-grasped (57, 65, 84, 86, 89) and late slip-outs of diagonal grasps (8, 22, 37, 38), while the two non-collision target failures (10, 15) held the cube throughout but sagged to 0.839 m — the mode the sag edit targets. I want a per-episode quasi-static prediction of the hover height with the saved weights: at equilibrium the policy's lift command equals the sag need (≈ the recorded hover command of the original policy, 0.00043 target / ~0.0001 train), so the predicted rise is (command_now − need)/|d command/d height| evaluated per episode with shift_obs; this tells me the expected margin above 0.84 m for the worst episodes (10, 15) and whether the train hover heights stay reasonable.

```python
Wcur = current_weights()
def hover_pred(Wd, o, dtab, need, idxs, win=100):
    rows=[]
    for i in idxs:
        seg = o[i,-win:]; 
        if (seg[:,2]>0.835).mean()<0.5: continue   # only episodes actually holding at the end
        a_now = vz(act_w(Wd,seg)).mean(); a_orig = vz(act(seg)).mean()
        a_up = vz(act_w(Wd, shift_obs(seg, 0.01))).mean(); a_dn = vz(act_w(Wd, shift_obs(seg,-0.01))).mean()
        slope = (a_dn - a_up)/2   # command decrease per cm height increase
        rise = (a_now-need)/slope if slope>1e-5 else np.nan
        rows.append(dict(ep=i, cz_rec=seg[:,2].mean(), vz_orig=a_orig, vz_now=a_now, slope=slope, rise_cm=rise, cz_pred=seg[:,2].mean()+rise/100))
    return pd.DataFrame(rows)
ht = hover_pred(Wcur, otg, dtg, 0.00043, range(20)); hr = hover_pred(Wcur, otr, dtr, 0.0001, range(100))
print('TARGET predicted hover (need 0.00043):'); print(ht.round(5).to_string(index=False))
print('train: recorded cz mean %.4f -> predicted mean %.4f, min %.4f, max %.4f ; rise mean %.2f cm (n=%d)' % (hr.cz_rec.mean(), hr.cz_pred.mean(), hr.cz_pred.min(), hr.cz_pred.max(), hr.rise_cm.mean(), len(hr)))
print('sanity: original policy recorded hover vz train mean %.5f (need used 0.0001), target %.5f (need used 0.00043)' % (hr.vz_orig.mean(), ht.vz_orig.mean()))
```