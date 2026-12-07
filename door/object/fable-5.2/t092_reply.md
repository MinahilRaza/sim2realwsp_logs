HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 91 is a clear result in favour of V10. At the ideally displaced state (hand exactly 45 mm inward along the lever, all observations consistent), V10's action mismatch against the original policy in the turn is 0.15-0.20 joint rms and 0.09-0.14 gripper, against 0.58-0.82 and 0.33-0.51 for V4. That is a three- to five-fold reduction exactly where the target failures occur. Approach improves slightly (0.13 against 0.19), pull improves (0.27 against 0.42), and hold is unchanged (0.35 against 0.34). The identity "edited policy on real observation equals original policy on virtual observation" holds to 3e-14 for V10.

The large gap between this test and run 80's test for V4 also tells me the network servoes stiffly on joint angles: a pose difference of a few millimetres changes actions by several tenths. So the hand will settle where the joint mapping puts it, which for V4 is 7-8 mm short in the turn and for V10 is within about 3 mm.

The one cost of V10 is the 3-4 mm overshoot toward the latch axis in the late turn and early pull. I now check that against the handle base cylinder (radius 25 mm at the axis, from remembered robosuite geometry, unverified): clearance of palm and fingers by phase, using the per-state shifts each variant realises. V10 is acceptable if clearance in turn and pull stays positive or no worse than V4's hold-phase figure; a strongly negative clearance in the turn would argue for scaling the bump term down.

```python
print('O_big equals successful training episodes in order:', bool(np.array_equal(OB, TR['obs'][succ_tr].reshape(-1, 64))))
print(inspect.getsource(hand_pts_handle_frame)[:900])

def clearance_by_phase(dp_world, R_CYL=0.025, y_lo=-0.025, y_hi=0.10):
    rec = []
    for k, i in enumerate(succ_tr):
        o = TR['obs'][i]
        ts = np.where((o[:, 13] > 0.02) | (np.linalg.norm(o[:, 10:13], axis=1) < 0.06))[0]
        if len(ts) == 0: continue
        H = hand_pts_handle_frame(TR, i, ts)
        Rw_ = handle_frames(TR, i)[ts]
        s_loc = np.einsum('tji,tj->ti', Rw_, dp_world[k * 500 + ts])        # shift in lever frame
        best = np.full(len(ts), np.inf); bestpart = {}
        for part in ['palm', 'f1', 'f2']:
            P = H[part] + s_loc[:, None, :]
            rad = np.sqrt((P[..., 0] + 0.125) ** 2 + P[..., 2] ** 2) - R_CYL
            rad = np.where((P[..., 1] > y_lo) & (P[..., 1] < y_hi), rad, np.inf)
            bestpart[part] = rad.min(axis=1)
            best = np.minimum(best, bestpart[part])
        rec.append(pd.DataFrame(dict(ep=i, t=ts, q=o[ts, 13], h=o[ts, 6], clr=best * 1e3, palm=bestpart['palm'] * 1e3, f1=bestpart['f1'] * 1e3, f2=bestpart['f2'] * 1e3)))
    return pd.concat(rec)

def clr_table(df, tag):
    ph = {'approach |q|<0.1,h<.05': (df.q.abs() < 0.1) & (df.h < 0.05), 'turn q 0.1-0.5': (df.q >= 0.1) & (df.q < 0.5) & (df.h < 0.05), 'turn q 0.5-0.9': (df.q >= 0.5) & (df.q < 0.9) & (df.h < 0.05),
          'turn q 0.9-1.13': (df.q >= 0.9) & (df.q < 1.13) & (df.h < 0.05), 'pull .05<h<.3': (df.h >= 0.05) & (df.h < 0.3), 'hold h>.3': df.h >= 0.3}
    rows = []
    for pn, mk in ph.items():
        c = df.clr[mk]; c = c[np.isfinite(c)]
        rows.append(dict(phase=pn, n=int(mk.sum()), min=c.min(), p01=c.quantile(0.01), p05=c.quantile(0.05), median=c.median(), frac_neg=(c < 0).mean(), frac_lt_minus3=(c < -3).mean(),
                         eps_with_neg=df.ep[mk][df.clr[mk] < 0].nunique()))
    print(tag); print(pd.DataFrame(rows).round(2).to_string())

zero_dp = np.zeros_like(dp10)
C0 = clearance_by_phase(zero_dp); C4 = clearance_by_phase(res['V4'][0]); C10 = clearance_by_phase(dp10)
clr_table(C0, 'TRAIN recorded (no shift)'); clr_table(C4, 'V4 realised shift'); clr_table(C10, 'V10 realised shift')
```