The grouped gains do slightly better than a uniform gain on every offline measure. The per-episode L1 distance to the training push pattern falls from 1.90 to about 1.04 (95% of target episodes improve), and direction is better preserved (cosine 0.97 in pull). But every variant changes the reach by 0.21-0.25. There is a failure mechanism I should respect: the 5 of 6 training failures that never turn the handle end with it pushed the wrong way (hfin -0.16 to -0.47). A faster, harder approach could raise that risk. So I want the extra gain to act only after the handle is engaged. The units are not separable by unsigned energy, but they may be separable by their signed contribution along the push direction in the turn and pull phase against the reach. I'll test that: select units whose contribution along the training push pattern is positive in turn and pull and about zero or negative in reach, then scale only their W2 columns.

```python
p = ref/np.linalg.norm(ref)          # training turn-phase push direction (7,)
Hs = H_tr                            # train-success h1 [E,500,256]
mu_reach = Hs[:,0:60].mean((0,1)); mu_turn = Hs[:,70:130].mean((0,1)); mu_pull = Hs[:,130:250].mean((0,1))
wp = (Worig['W2'][:7].T @ p)         # (256,) projection of each unit's output weights on push direction
c_reach, c_turn, c_pull = wp*mu_reach, wp*mu_turn, wp*mu_pull
print('total projection reach %.2f turn %.2f pull %.2f (b2 proj %.2f)'%(c_reach.sum(), c_turn.sum(), c_pull.sum(), Worig['b2'][:7]@p))
# signed selection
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