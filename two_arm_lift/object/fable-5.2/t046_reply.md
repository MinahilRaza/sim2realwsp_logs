HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's timed, saturated shoulder descent then lands the open gripper on the rim or bar top before it is horizontally aligned and stalls there, and its absolute hold height leaves a thinner lift margin.

Run 45 showed that the per-robot alignment directions have the right mean behaviour: about 1 when misaligned at any height, about 0 when aligned, monotone in the alignment fraction, and unaffected by the other robot. Their spread is too large, though. Robot0's aligned twins range from -0.64 to +0.80 (5th to 95th percentile), and the hold phase ranges from -0.32 to +0.49 for robot0 and -0.98 to +0.51 for robot1. At a strength near 3 that would add shoulder-command noise of order 1 in the hold phase, far worse than the phase direction's hold spread of about +-0.11. So alignment is not a clean linear feature of h1, and it can at most be a small add-on to the phase direction to widen the descend-when-aligned margin. Whether even that is tolerable depends on how much headroom the shoulder command has in each phase, so this run measures the pre-clip shoulder command per time window in the training and target rollouts. If the lift and hold shoulder commands are small and finely regulated, extra noise is harmful and I stay with the pure phase delay; if they are deeply saturated, a mixed direction becomes viable.

```python
def preclip_of(Wx, obs):
    return policy_forward(Wx, np.asarray(obs, dtype=np.float32).reshape(-1, 119))[5]
# check that index 5 is the pre-clip output
o_chk = preclip_of(W_orig, obs_tr[:2, :50]); a_chk2 = policy_act(W_orig, obs_tr[:2, :50].reshape(-1, 119))
print('policy_forward out is pre-clip:', np.abs(o_chk).max() > 1.0, '| clip(out)==policy_act:', np.abs(np.clip(o_chk, -1, 1) - a_chk2).max())
PC_tr = preclip_of(W_orig, obs_tr).reshape(100, 500, 16); PC_tg = preclip_of(W_orig, obs_tg).reshape(20, 500, 16)
wins = (('t0-12', slice(0, 13)), ('t13-24', slice(13, 25)), ('t25-40', slice(25, 41)), ('t41-50', slice(41, 51)), ('t51-90', slice(51, 91)), ('t91-150', slice(91, 151)), ('t151-499', slice(151, 500)))
succ_tr = tr['success'].astype(bool); succ_t = tg['success'].astype(bool)
for r in (0, 1):
    j = 8 * r + 1
    print(f'--- robot{r} shoulder pre-clip, percentiles 5/25/50/75/95 | share |pre|>1')
    for nm, sl in wins:
        a = PC_tr[succ_tr][:, sl, j].ravel(); b = PC_tg[succ_t][:, sl, j].ravel(); c = PC_tg[~succ_t][:, sl, j].ravel()
        print(f'  {nm:9s} train-succ {pct(a)} sat {np.mean(np.abs(a) > 1):.2f} | target-succ {pct(b)} sat {np.mean(np.abs(b) > 1):.2f} | target-fail {pct(c)} sat {np.mean(np.abs(c) > 1):.2f}')
# all joints during hold: which joints carry the load (median pre-clip, train successes, t151-499)
for r in (0, 1):
    a = PC_tr[succ_tr][:, 151:, 8*r:8*r+8].reshape(-1, 8)
    print(f'robot{r} hold pre-clip median per joint + gripper: {np.round(np.median(a, 0), 2)}; sd {np.round(a.std(0), 2)}')
# per-episode systematic component vs within-episode noise of hold shoulder command
for r in (0, 1):
    a = PC_tr[succ_tr][:, 151:, 8*r+1]
    print(f'robot{r} hold shoulder: between-episode sd of mean {a.mean(1).std():.3f}, within-episode sd (median) {np.median(a.std(1)):.3f}')
```