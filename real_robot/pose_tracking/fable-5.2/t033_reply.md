HYPOTHESIS: Two causes: (1) the policy's velocity feedback (joint target shifts of up to 0.45 rad per rad/s) has a loop gain well above 1 at the oscillation frequency once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

Scaling the velocity inputs removes the oscillation in the pessimistic offline loop as predicted: at scale 0.5 two to three of the four goals still oscillate, at 0.25 only goal 0 does (with the ideal shoulder), and at 0.1 and 0 all four are completely still in both arm variants. The fingertip then sits at the static hold offset (0.033, 0.042, 0.048 and 0.069 m for goals 1, 2, 3 and 0), so goal 3 is on the threshold and goal 0 fails; with shoulder play, goal 3 lands at 0.057 m. So the velocity edit alone would fix the oscillation but leave success depending on the standing offset, and the second cause must be fixed too. Next I will compare two different fixes for the offset in the static analysis over all 100 training goals: routing the policy's own pitch and roll commands from the action history into the first layer's reading of body pitch and roll (at several strengths), against scaling the error inputs (x1.5, x2, x3). I will report the distribution of predicted hold errors and how many goals end below 0.05 m and below the hold gate's 0.02 m entry radius.

```python
def fixed_point_batch(Wd, TGT, Q0, A0, F1X, iters=400, alpha=0.2, base=None):
    Q = np.array(Q0, float); A = np.array(A0, float); n = len(Q)
    b = np.r_[np.zeros(6), [0, 0, -1.0], [0, 0, 0.52]] if base is None else np.asarray(base, float)
    for it in range(iters):
        Q7 = np.c_[Q, F1X]; tip, _ = fk(Q7)
        frame = np.c_[Q7 - DEFQ, np.zeros((n, 7)), TGT, 5.0*(TGT - tip), np.zeros((n, 3))]
        X = np.c_[np.tile(b, (n, 1)), np.tile(frame, (1, 6)), np.tile(A, (1, 10))]
        A = np.clip(fwd_batch(Wd, X), -3, 3)
        dQ = np.clip(CENTER + np.clip(A[:, :6], -1, 1)*HALF, LO, HI) - Q; Q = Q + alpha*dQ
    tip, _ = fk(np.c_[Q, F1X])
    return Q, A, TGT - tip, np.abs(dQ).max(1)

def edit_body_route(Wd, kappa_p, kappa_r, lags=range(10)):
    """First layer reads body pitch/roll (obs 9,10; gravity x,y = obs 6,7) additionally from the policy's own body commands
    in the action history: pitch += kappa_p*0.18*mean(a6), roll += kappa_r*0.20*mean(a7)."""
    W2 = {k: v.copy() for k, v in Wd.items()}; W0 = W2['W0']; lags = list(lags)
    dp = 0.18*(Wd['W0'][:, 9] + Wd['W0'][:, 6]); dr = 0.20*(Wd['W0'][:, 10] - Wd['W0'][:, 7])
    for l in lags:
        W0[:, 150 + 9*l + 6] += kappa_p*dp/len(lags); W0[:, 150 + 9*l + 7] += kappa_r*dr/len(lags)
    return W2
ERR_COLS = np.concatenate([fidx(h, 'err') for h in range(6)])

ks_all = [k for k in range(100) if R['end_reason'][k] != 'contact' and np.isfinite(HOLD[k]['q']).all()]
TGT = np.array([HOLD[k]['tgt'] for k in ks_all]); Q0 = np.array([HOLD[k]['q'] for k in ks_all]); A0 = np.array([HOLD[k]['a'] for k in ks_all]); F1 = np.array([HOLD[k]['f1x'] for k in ks_all])
variants = [('original', Wn)] + [(f'body route k={kp}', edit_body_route(Wn, kp, kp)) for kp in [0.4, 0.65, 0.8, 1.0]] \
         + [('pitch only k=0.65', edit_body_route(Wn, 0.65, 0.0))] + [(f'err x{c}', scale_cols(Wn, ERR_COLS, c)) for c in [1.5, 2.0, 3.0]] \
         + [('route 0.65 + err x1.5', scale_cols(edit_body_route(Wn, 0.65, 0.65), ERR_COLS, 1.5))]
print(f'Static hold error over {len(ks_all)} training goals (m): percentiles, counts, and the four target goals (train k=0..3)')
rec = {}
for name, Wv in variants:
    Q, A, E, res = fixed_point_batch(Wv, TGT, Q0, A0, F1); d = np.linalg.norm(E, axis=1); rec[name] = (Q, A, d, res)
    print(f'{name:24s} p50 {np.median(d):.3f} p90 {np.percentile(d, 90):.3f} max {d.max():.3f} | <0.05: {(d < 0.05).sum():3d}  <0.035: {(d < 0.035).sum():3d}  <0.02: {(d < 0.02).sum():3d} | not converged {(res > 1e-4).sum():2d} | g0..g3: {d[:4].round(3)} | max |a6|,|a7| {np.abs(A[:, 6]).max():.2f} {np.abs(A[:, 7]).max():.2f}')
```