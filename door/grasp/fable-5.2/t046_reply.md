HYPOTHESIS: The target gripper is weak (finger speed capped near 0.05 m/s versus 0.157 in training), so finger 0 cannot open while its tip overlaps the handle in depth; the policy reads opening almost only from finger 1, believes the gripper is open and keeps pushing, and later under-commands the pull.

The helper sources confirm how the edit was built: the injected vector is the network's own mean hidden shift when both fingers read 2.5 cm less open, taken on training entry states, and the detector is a tanh of (lag minus 3.5 mm)/1.25 mm minus handle and hinge terms. Now I test whether the retreat it produces is self-limiting. I take real approach-phase states from both environments, bin them by how far the handle is ahead of the gripper in depth, and compare the commanded depth motion for four cases: original policy with recorded fingers, original with the stuck pattern (finger 0 closed, finger 1 open), edited with the stuck pattern, and original with both fingers closed (the natural "not open yet" situation). If the edited policy with stuck fingers retreats only when close and holds or advances when farther away, like the original does with a closed gripper, the standoff is stable. A uniform retreat at every depth would mean the arm could wander off while the slow finger opens.

```python
def binned(O, HL, Wd, f=None, tmin=15, tmax=110, label=''):
    t = np.arange(500)[None, :].repeat(O.shape[0], 0)
    m = (t >= tmin) & (t < tmax) & (O[:, :, 13] < 0.15) & (O[:, :, 13] > -0.1) & (O[:, :, 6] < 0.02)
    S = O[m].copy(); hx = HL[m][:, 0]
    if f is not None:
        S = with_fingers(S, f[0], f[1])
    a = a_out(Wd, S)
    dl = local_disp(a)
    bins_ = [0.015, 0.03, 0.04, 0.05, 0.065, 0.085, 0.12, 0.2]
    row = []
    for lo_, hi_ in zip(bins_[:-1], bins_[1:]):
        mm = (hx >= lo_) & (hx < hi_)
        row.append('%+6.1f/%+5.2f(n%4d)' % (dl[mm, 0].mean() if mm.sum() else np.nan, a[mm, 7].mean() if mm.sum() else np.nan, mm.sum()))
    print('%-34s' % label, ' '.join(row))
WFULL_ = {k: np.asarray(v) for k, v in W_cur.items()}
WORIG_ = {k: np.asarray(v) for k, v in W_orig.items()}
print('commanded depth change of handle in gripper frame, mm/step (+ = retreat, - = advance) / gripper cmd a7 ; bins of handle depth hl_x (m): 15-30,30-40,40-50,50-65,65-85,85-120,120-200 mm')
for nm, O, HL in [('TRAIN', Otr, HLt), ('TARGET', Otg, HLg)]:
    print(nm)
    binned(O, HL, WORIG_, None, label='orig, recorded fingers')
    binned(O, HL, WFULL_, None, label='EDIT, recorded fingers')
    binned(O, HL, WORIG_, (0.0, -0.038), label='orig, stuck (0,-.038)')
    binned(O, HL, WFULL_, (0.0, -0.038), label='EDIT, stuck (0,-.038)')
    binned(O, HL, WFULL_, (0.02, -0.038), label='EDIT, half-lag (.02,-.038)')
    binned(O, HL, WFULL_, (0.032, -0.039), label='EDIT, lag 7mm (.032,-.039)')
    binned(O, HL, WORIG_, (0.0, 0.0), label='orig, both closed (0,0)')
    binned(O, HL, WORIG_, (0.015, -0.015), label='orig, sym 15mm')
    binned(O, HL, WORIG_, (0.04, -0.04), label='orig, fully open')
    binned(O, HL, WFULL_, (0.04, -0.04), label='EDIT, fully open')
```