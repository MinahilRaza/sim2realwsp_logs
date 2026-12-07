HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle, so it reaches bar height about 5 cm inward. The outer finger lands on top of the bar (or the inner finger on the rim), and the policy then keeps pressing down hard, which locks the gripper there. A secondary effect: it holds the pot about 2.8 cm lower than in training.

In the stalled target states the policy is only partly saturated (33% of joint actions). It commands a strong downward motion (-22 mm/step for robot0, -18 for robot1) with a smaller outward component (-15 and -7 mm/step), so it pushes the finger into the bar top. A pre-clip upward drive of amplitude about 2 cancels that downward push while keeping most of the outward push (robot0: z -0.9, outward -13 mm/step). That is the force pattern that lets the finger slide off the bar top to the outside, where the bar ends up between the fingers. Such stalls also occur, more briefly, in training (29 episodes for robot0).

So a deficit-gated drive (horizontal distance minus height above the bar, above a threshold) looks like a physically sensible recovery controller. Before I build it into repurposed units, I need two numbers:
1. How cleanly a threshold on the true deficit separates target stalls from normal training states, by phase.
2. Which h0 and h1 units matter least, measured as the action change when each is mean-ablated, so they can be repurposed.

The idea is supported if a threshold around 2 cm fires on most target stalls but rarely in the training approach and hold states.

```python
def deficit(O_, r):
    g2 = O_[..., 13+3*r:16+3*r]
    return np.linalg.norm(g2[..., :2], axis=-1) + g2[..., 2]   # dxy - height above handle
for env, D in [('TR',tr),('TG',tg)]:
    ph_ = D['phases']; O_ = D['obs']
    for r in (0,1):
        dfc = deficit(O_, r)
        gr = ph_[..., 2+r]; held_ = ph_[...,2]&ph_[...,3]&ph_[...,4]
        st_ = stalled_mask(D, r)
        appr_ = np.zeros_like(gr); appr_[:, :40] = True
        s_ = f'{env} r{r}:'
        for th_ in [0.015, 0.02, 0.025]:
            s_ += f' th{th_*100:.1f}: appr {np.mean(dfc[appr_]>th_):.2f} stalled {np.mean(dfc[st_]>th_) if st_.any() else np.nan:.2f} grasped {np.mean(dfc[gr]>th_):.2f} held {np.mean(dfc[held_]>th_) if held_.any() else np.nan:.2f} all {np.mean(dfc>th_):.2f} |'
        print(s_)
# unit importance (mean-ablation) on train states
Osub = tr['obs'].reshape(-1,119)[::20]
x_,p0_,H0_,p1_,H1_,out_ = policy_forward(orig, Osub)
a_ref = np.clip(out_,-1,1)
imp0 = np.zeros(256); imp1 = np.zeros(256)
for k_ in range(256):
    H0m = H0_.copy(); H0m[:,k_] = H0_[:,k_].mean()
    a_k = np.clip(np.tanh(H0m@orig['W1'].T+orig['b1'])@orig['W2'].T+orig['b2'],-1,1); imp0[k_] = np.abs(a_k-a_ref).mean()
    a_k2 = np.clip(out_ + np.outer(H1_[:,k_].mean()-H1_[:,k_], orig['W2'][:,k_]),-1,1); imp1[k_] = np.abs(a_k2-a_ref).mean()
o0_ = np.argsort(imp0); o1_ = np.argsort(imp1)
print('least important h0:', [(int(k_), round(imp0[k_],4)) for k_ in o0_[:20]])
print('least important h1:', [(int(k_), round(imp1[k_],4)) for k_ in o1_[:8]], 'median imp0', np.median(imp0).round(4), 'imp0[7]', imp0[7].round(4), 'imp1[150]', imp1[150].round(4))
```