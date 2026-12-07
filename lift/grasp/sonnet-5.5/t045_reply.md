HYPOTHESIS: in the target, the gripper-close command fires earlier, about 4–5 steps sooner, while the eef is still ~1–2 cm above the cube centre. The pads then catch the top of the cube or a corner instead of its sides. This would be driven by some input channel that the policy uses as its "ready to close" signal, and whose value differs slightly in the target. The evidence is ep 6: a7 differs at step 82 (−0.55 vs −0.78) while g2c and the fingers are identical to 0.1 cm.

I need to find which observation channels differ in normalised units at steps 76–86, and then test by counterfactual forward passes whether swapping those channels from the target into the train observation reproduces the target's a7.

```python
W = current_weights()
def fwd(obs): return policy_forward(W, obs)
e=6
for t in [60,70,76,78,80,81,82,83,84]:
    xt = normalize(O_tr[e,t]); xg = normalize(O_tg[e,t])
    d = xg-xt
    top = np.argsort(-np.abs(d))[:5]
    names = []
    for i in top:
        for k,v in OBS_FIELDS.items():
            if v.start<=i<v.stop: names.append(f"{k}[{i-v.start}]")
    a_tr = fwd(O_tr[e,t])[-1]; a_tg = fwd(O_tg[e,t])[-1]
    print(t, 'maxabs dx', np.abs(d).max().round(4), list(zip(names, d[top].round(4))), 'a7 tr/tg', a_tr[7].round(3), a_tg[7].round(3), 'rec a7', A_tr[e,t,7].round(3), A_tg[e,t,7].round(3))
# Check that policy_act reproduces recorded actions
pa = np.array([fwd(O_tr[e,t])[-1] for t in range(0,500,1)])
print('recon err train ep6', np.abs(pa-A_tr[e]).max())
```