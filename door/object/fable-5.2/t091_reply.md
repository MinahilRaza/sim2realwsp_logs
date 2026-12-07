HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 90 failed before producing any result. The cause is mine: in run 82 I reused the name `sig` for a function-signature string, overwriting the normalisation scale that my builder relied on. Nothing was saved and the stored edit is untouched.

I will rerun the same test with the normalisation scale and mean recomputed locally from `NORM` under new names, so the builder no longer depends on that global. The plan and the acceptance criterion are unchanged: build V10 in memory, confirm the rebuilt V4 matches the saved edit exactly, confirm the identity "edited policy on real observation equals original policy on virtual observation", and compare V4 with V10 on the equivariance test by phase. V10 is adopted only if it reduces the turn-phase mismatch without increasing it in the other phases.

```python
SIG_N = np.sqrt(NORM['obs_var'] + NORM['epsilon']).astype(np.float64)
MU_N = np.asarray(NORM['obs_mean'], dtype=np.float64)

def build_affine(G, L, c, k):
    Mraw = G @ L; craw = G @ c + k
    Wd = {n_: load_original(n_).astype(np.float64) for n_ in NAMES}
    Wn = Wd['W0'] / SIG_N[None, :]
    Wd['W0'] = Wd['W0'] + (Wn @ Mraw) * SIG_N[None, :]
    Wd['b0'] = Wd['b0'] + Wn @ (Mraw @ MU_N + craw)
    return Wd

g_full = np.zeros(64); g_full[14:21] = -g_vec; g_full[21:28] = np.sin(Q_mid) * g_vec; g_full[28:35] = -np.cos(Q_mid) * g_vec
G_V10 = G_V4 + np.outer(g_full, w_b)
W_V4 = build_affine(G_V4, L4, c4, np.zeros(64))
W_V10 = build_affine(G_V10, L4, c4, -g_full)
print('W_V4 equals saved edit:', float(np.abs(W_V4['W0'] - load('W0')).max()), float(np.abs(W_V4['b0'] - load('b0')).max()))
rng = np.random.default_rng(0); ii = rng.choice(len(OB), 2000, replace=False)
Ov = OB[ii] + (OB[ii] @ L4.T + c4) @ G_V10.T - g_full[None, :]
print('V10 identity (edited(obs) vs orig(virtual obs)) max abs action diff:', float(np.abs(raw_out(W_V10, OB[ii]) - raw_out(Worig, Ov)).max()))

idx = np.arange(0, len(OB), 5)
Oh = OB[idx]; lh_ = lB[idx]; qh = qB[idx]; hh_ = hB[idx]; dh_ = dB[idx]; th = tB[idx]
Otrue = cf_obs(Oh, -0.045 * lh_)
a_ref = raw_out(Worig, Oh)
tests = {'t<5': th < 5, 'reach t 5-20': (th >= 5) & (th < 20), 'approach t 20-35': (th >= 20) & (th < 35) & (np.abs(qh) < 0.1),
         'near, |q|<0.1, h<.05, t<90': (dh_ < 0.06) & (np.abs(qh) < 0.1) & (hh_ < 0.05) & (th < 90),
         'turn q 0.1-0.5': (qh >= 0.1) & (qh < 0.5) & (hh_ < 0.05), 'turn q 0.5-0.9': (qh >= 0.5) & (qh < 0.9) & (hh_ < 0.05), 'turn q 0.9-1.13': (qh >= 0.9) & (qh < 1.13) & (hh_ < 0.05),
         'pull .05<h<.3': (hh_ >= 0.05) & (hh_ < 0.3), 'hold h>.3': hh_ >= 0.3}
rows = []
A_EQ = {}
for nm, Wd in (('V4', W_V4), ('V10', W_V10)):
    a_e = raw_out(Wd, Otrue); A_EQ[nm] = a_e
    for tn, mk in tests.items():
        rows.append(dict(edit=nm, phase=tn, n=int(mk.sum()), joint_rms=np.sqrt(((a_e - a_ref)[mk, :7] ** 2).mean()), grip_abs=np.abs((a_e - a_ref)[mk, 7]).mean(),
                         clipped_joint_rms=np.sqrt(((np.clip(a_e, -1, 1) - np.clip(a_ref, -1, 1))[mk, :7] ** 2).mean())))
df = pd.DataFrame(rows).pivot(index='phase', columns='edit', values=['joint_rms', 'clipped_joint_rms', 'grip_abs']).loc[list(tests.keys())]
print(df.round(3).to_string())
print('n per phase:', {tn: int(mk.sum()) for tn, mk in tests.items()})
```