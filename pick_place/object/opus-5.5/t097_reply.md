HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

The grip-bias fix F1 does deepen grasps (target P^ 0.77 at −0.6, 0.81 at −1.0), but it also flips the gripper sign while holding. At −1.0, 26% of training episodes would release more than 5 steps early, and releases over the compartment fall from 0.95 to 0.62. The perception remap F2 deepens grasps by an equal or larger amount and keeps release timing intact: median −1 to −2 steps, 2% early, over-compartment 0.89 in train and 0.83 = 0.83 in target. So F2 addresses the cause, the policy's misperception of where the carton top is relative to its hand, and is the safer fix.

Next I pick the set point by a stated criterion: the shift that restores the training-environment distribution of close depth relative to the carton top. The target is a median of about 3.2 cm, with about 25% of closes shallower than 2 cm including above-top closes. I also check robustness across carton heights (5.0-8.1 cm half-heights) and how deep the deepest grasps go, which is the floor-collision risk. As a third alternative I test F2 geometric plus a small grip bias.

```python
def depth_stats(Wc, top=TOP_TG, dzm=-0.0185):
    res=surrogate2(Wc,Oo,Oa,5,190,top,dz_milk=dzm); d=res[:,1]; dd=np.where(np.isnan(d),-1,d)
    return np.nanmedian(d), (dd<0.02).mean(), np.nanpercentile(d,95), np.nanmax(d), ptab_tg(d).mean() if top==TOP_TG else ptab_tr(d).mean()
m_, sh_, p95_, mx_, P_ = depth_stats(W_orig, TOP_TR, 0.0)
print(f"REFERENCE base in TRAIN env: median depth {100*m_:.1f}cm, shallow(<2cm incl above) {sh_:.2f}, p95 {100*p95_:.1f}, max {100*mx_:.1f}")
for Dh in [0.042, 0.046, 0.050, 0.055, 0.060, 0.065]:
    Wc = build_F2(W_orig, dq=dq_mn.mean(0)*Dh/0.01, dzh=Dh, dzm=0.0185)
    m_, sh_, p95_, mx_, P_ = depth_stats(Wc)
    print(f"F2 dzh={Dh:.3f} TARGET median {100*m_:.1f}cm shallow {sh_:.2f} p95 {100*p95_:.1f} max {100*mx_:.1f} P^ {P_:.2f} | grid {surr_grid(Wc)}")
W_c = build_F2(W_orig); W_c['b2'] = W_c['b2'].copy(); W_c['b2'][7] -= 0.4
m_, sh_, p95_, mx_, P_ = depth_stats(W_c); print(f"F2 .037 + F1 -0.4 TARGET median {100*m_:.1f} shallow {sh_:.2f} P^ {P_:.2f}")
release_analysis2(tr, tf=tfD(0.037), shift=-0.4, label='rel train F2.037+F1-.4')
```