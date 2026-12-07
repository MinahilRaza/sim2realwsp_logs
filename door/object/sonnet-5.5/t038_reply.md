HYPOTHESIS: The target handle has a much stronger return spring or resistance, which pushes the compliant arm back, so the policy's learned push falls well short and must be made stronger, ideally only after the handle is engaged so that the reach is not disturbed.

Run 19 showed that a joint-grouped arm gain (2 on most joints, 3.5-4 on joints 2 and 3) improves 95% of target episodes toward the training push pattern. It also changes the reach actions by about 0.21, which could raise the risk of knocking the handle the wrong way on first contact. I'll now test a phase-selective version. It scales only the output weights of units whose signed contribution along the training push direction is positive in turn and pull and zero or negative in reach. The check is the target turn-phase push against the training reach change.

```python
p = ref/np.linalg.norm(ref)
Hs = H_tr
mu_reach = Hs[:,0:60].mean((0,1)); mu_turn = Hs[:,70:130].mean((0,1)); mu_pull = Hs[:,130:250].mean((0,1))
wp = (Worig['W2'][:7].T @ p)
c_reach, c_turn, c_pull = wp*mu_reach, wp*mu_turn, wp*mu_pull
print('total projection reach %.2f turn %.2f pull %.2f (b2 proj %.2f)'%(c_reach.sum(), c_turn.sum(), c_pull.sum(), Worig['b2'][:7]@p))
for thr in [0.0, 0.01, 0.02]:
    S = (c_turn>thr) & (c_pull>thr) & (c_reach<=0.0)
    print('thr',thr,'n units',S.sum(),' proj in reach %.2f turn %.2f pull %.2f'%(c_reach[S].sum(), c_turn[S].sum(), c_pull[S].sum()))
def make_unit_sel(S, s):
    Wc = {n: Worig[n].copy() for n in NAMES}
    Wc['W2'][:7, S] *= s
    return Wc
for thr in [0.0,0.01]:
    S = (c_turn>thr) & (c_pull>thr) & (c_reach<=0.0)
    for s in [2.0,3.0,4.0]:
        eval_cand(make_unit_sel(S,s), f'sel thr{thr} n{S.sum()} s{s}')
```