HYPOTHESIS: The target gripper is weak (finger speed capped near 0.05 m/s versus 0.157 in training), so finger 0 cannot open while its tip overlaps the handle in depth; the policy reads opening almost only from finger 1, believes the gripper is open and keeps pushing, and later under-commands the pull.

This run shows the handle and hinge terms in the detector are essential: lags of 3-10 mm with the handle fully turned occur in many healthy training pulls (episodes 0, 3, 19, 46, 57, 64, 85 and others, all successes, at steps 133-186), and the detector must stay silent there. In contrast, every lag state with the handle below 0.6 rad belongs to a stall, and none exist between 0.6 and 1.2 rad. It also shows the weak cases (target ep14, training ep11) are jams very near full opening, with finger 0 at 0.031-0.036 and a lag of only 4-8 mm. A few successful training episodes show brief lags of 3-4 mm, so the margin is thin and the threshold should stay where it is. The 4 cm ("reads closed") injection vector points the same way as the saved one (cosine 0.9993) and is 1.33 times larger. Since closed-loop behaviour is decided at the onset of a stall, I will now trace the onset in target episodes 5 and 14 step by step, with the detector value and the commanded depth motion for the saved edit, the 4 cm variant, and both with the detector forced fully on. A timely reversal at onset would mean the current design is adequate; a delayed or partial one tells me which ingredient (detector sharpness or injection strength) to change.

```python
def with_v(Wd, vnew):
    Wn = {kk: vv.copy() for kk, vv in Wd.items()}
    old_half = Wd['W1'][:, 61].copy()
    Wn['W1'][:, 61] = vnew / 2
    Wn['b1'] = Wd['b1'] - old_half + vnew / 2
    return Wn
v40 = shift_vec(WRE, REF, 0.04)
W40 = with_v(WFULL_, v40)
def forced(Wd, S):
    # action with detector forced fully on: add W1[:,61]*(1-h61) to pre1
    x, pre0, h0, pre1, h1, out = policy_forward(Wd, S)
    h0f = h0.copy(); h0f[:, 61] = 1.0
    h1f = np.tanh(h0f @ Wd['W1'].T + Wd['b1'])
    return np.clip(h1f @ Wd['W2'].T + Wd['b2'], -1, 1)
def onset(O, HL, e, t0, t1, step=1):
    print(' t   f0     f1     v0     lag(mm) hq    hl_x   hl_y   det | x cmd (mm/step,+retreat): orig  saved  c40  saved-forced c40-forced | a7 orig saved')
    S = O[e, t0:t1:step]
    ao = a_out(WORIG_, S); a1 = a_out(WFULL_, S); a4 = a_out(W40, S); a1f = forced(WFULL_, S); a4f = forced(W40, S)
    g = gate_val(WFULL_, S)
    for i, t in enumerate(range(t0, t1, step)):
        o = S[i]
        print(' %3d %.4f %.4f %+.3f %5.1f  %+.3f %.4f %+.4f %.2f | %+6.1f %+6.1f %+6.1f %+6.1f %+6.1f | %+.2f %+.2f' % (t, o[60], o[61], o[62], -1000 * (o[60] + o[61]), o[13], HL[e, t, 0], HL[e, t, 1], g[i],
              local_disp(ao[i])[0], local_disp(a1[i])[0], local_disp(a4[i])[0], local_disp(a1f[i])[0], local_disp(a4f[i])[0], ao[i, 7], a1[i, 7]))
print('TARGET ep14 (fail)'); onset(Otg, HLg, 14, 40, 72, 2)
print('TARGET ep5 (fail)'); onset(Otg, HLg, 5, 28, 60, 2)
print('TRAIN ep11 (fail)'); onset(Otr, HLt, 11, 44, 70, 2)
```