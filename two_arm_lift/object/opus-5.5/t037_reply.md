HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out; mass ~unchanged). The policy's feedforward, contact-stopped approach brings the open fingertips down onto the top of the handle bars (side or outer bar) about 2.8 cm "early", before the gripper is over its grasp corner, and the arm jams there. The lift also stops at about the training absolute height, leaving the bottom marginal.

The step-by-step traces settle the contact geometry. In all three jammed episodes the vertical motion stops at steps 14–18 with the grip site ≈ +2.0 cm above the handle-bar centre. That is a fingertip resting on the bar top (bar radius 1 cm), with one pad directly over a side bar (lat ≈ ±4.1–4.5) or near the outer bar, while the gripper is still ~4.3 cm inboard. Out and lateral motion then also freeze through friction. So the approach must reach bar height about 2.8 cm "later" relative to its horizontal progress. The network has no input pathway that can deliver this, because its descent is feedforward. A fix therefore needs an approach-phase–gated change in how far the arm descends. To see whether the network already contains a usable approach-phase signal, I'll look at hidden-unit activations across phases (approach 0–15, pre-grasp 20–35, grasp/lift 40–80, hold 150+). I'm looking for units saturated at one sign during the approach and at the opposite sign or near zero afterwards, in both environments.

```python
def acts(O): 
    x, pre0, h0, pre1, h1, out = policy_forward(Wo, O); return h0, h1
phase_sl = {'appr0-15': (0,16), 'pre20-35': (20,36), 'grasp40-80': (40,81), 'hold150+': (150,500)}
stats = {}
for nm, O_ in [('train', Otr), ('target', To)]:
    for ph_, (a,b) in phase_sl.items():
        X = O_[:, a:b].reshape(-1,119)
        if len(X) > 6000: X = X[np.random.default_rng(0).choice(len(X), 6000, replace=False)]
        h0, h1 = acts(X)
        stats[(nm, ph_, 0)] = h0.mean(0); stats[(nm, ph_, 1)] = h1.mean(0)
        stats[(nm, ph_, '0min')] = np.percentile(h0, 5, 0); stats[(nm, ph_, '0max')] = np.percentile(h0, 95, 0)
        stats[(nm, ph_, '1min')] = np.percentile(h1, 5, 0); stats[(nm, ph_, '1max')] = np.percentile(h1, 95, 0)
for L in [0, 1]:
    a = stats[('train','appr0-15',L)]; g = stats[('train','grasp40-80',L)]; hd = stats[('train','hold150+',L)]; p = stats[('train','pre20-35',L)]
    lo_a = stats[('train','appr0-15',f'{L}min')]; hi_a = stats[('train','appr0-15',f'{L}max')]
    lo_h = stats[('train','hold150+',f'{L}min')]; hi_h = stats[('train','hold150+',f'{L}max')]
    lo_g = stats[('train','grasp40-80',f'{L}min')]; hi_g = stats[('train','grasp40-80',f'{L}max')]
    sep = np.minimum(lo_a - np.maximum(hi_h, hi_g), 9)  # approach high, later low
    sep2 = np.minimum(np.minimum(lo_h, lo_g) - hi_a, 9)
    best = np.argsort(-np.maximum(sep, sep2))[:8]
    print(f'layer{L}: units best separating approach vs grasp/hold (train): unit, mean appr, pre, grasp, hold, separation margin | target appr, pre')
    for k in best:
        print('   ', k, a[k].round(2), p[k].round(2), g[k].round(2), hd[k].round(2), max(sep[k], sep2[k]).round(2), '|', stats[('target','appr0-15',L)][k].round(2), stats[('target','pre20-35',L)][k].round(2))
```