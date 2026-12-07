HYPOTHESIS: the pot-position sensor fault (+9.8 mm world-x bias and about 3 mm white noise) perturbs the approach. The simple "offset along the bar" geometry predicts that the bias should hurt robot1 more (it pushes robot1's grip outward in 86% of cases and robot0's inward), yet robot0 is the one failing. So the damage to robot0 probably comes through the policy's own state-dependent reaction during the approach, and possibly mainly through the noise rather than the bias.

The geometry result contradicts the naive bias story, so I need to apportion the approach divergence causally between bias and noise. Before contact (steps 0 to 14) the pot is static, so the corruption at each step is c_t = observed target pot position − twin's pot position = bias + noise_t, which is exactly known. For each target episode I will compute the accumulated joint-target displacement 0.05·Σ_t[a(obs) − a(obs − c_t)], and split it into a bias-only part and a noise-only part, per robot. Whichever part dominates robot0's early divergence is the main pathway to fix.

```python
def effect_split(k, T=15):
    s=seeds[k]; out=np.zeros((3,16))
    for t in range(T):
        o = O_tg[k,t]; c = f(o,'pot_pos')-f(O_tr[s,t],'pot_pos')
        clean = corrupt(o[None], -c)[0]
        a_full = policy_act(W,o[None])[0]; a_clean = policy_act(W,clean[None])[0]
        a_bias = policy_act(W,corrupt(clean[None],bias_vec))[0]; a_noise=policy_act(W,corrupt(clean[None],c-bias_vec))[0]
        out += 0.05*np.stack([a_full-a_clean, a_bias-a_clean, a_noise-a_clean])
    return out
res = np.array([effect_split(k) for k in range(20)])  # 20,3,16
for r,sl in [(0,slice(0,7)),(1,slice(8,15))]:
    print('robot',r,'accumulated joint-target displacement over steps 0-14 (rad, norm over 7 joints), median across eps: full/bias/noise',
          np.round(np.median(np.linalg.norm(res[:,:,sl],axis=-1),0),4))
print('per-episode robot0 norms full/bias/noise:')
print(np.round(np.linalg.norm(res[:,:,0:7],axis=-1),4).T)
print('bias-part direction consistency (robot0): mean vector', np.round(res[:,1,0:7].mean(0),4))
```