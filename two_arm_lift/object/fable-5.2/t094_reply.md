HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold; a residual weak bin (robot1, yaw ≥ 40°) comes from the wider body under its outer finger.

The value 1.4117 is stored as `g1_rule`, so it came from a rule and not from picking a best score, but the rule itself is not visible in the variables. The sweep arrays `g1s` and `g0s` look like the median early shoulder command at ten strengths, which suggests the rule was a zero crossing or a statistic of robot1's early drive. I will test the obvious candidates directly: the median early (steps 3-12) pre-clip shoulder drive of robot1 under B, separately on training and target recorded states, their minimum, and lower percentiles, and see which reproduces 1.4117. If one matches, I will know what `best_2` stands for and can judge it against the `best_1` rule (mean of the two medians, 1.97) on principle. If none matches, I will treat 1.41 as unexplained and fall back to the documented rule.

```python
import numpy as np
obs_trA = trD['obs']; obs_tgA = tgD['obs']
def pre_sh(Wx, X):
    out_ = policy_forward(Wx, X.reshape(-1, 119).astype(np.float32))[5]
    return out_.reshape(X.shape[:-1] + (16,))
pcT = pre_sh(W_B, obs_tgA[:, 3:13]); pcR = pre_sh(W_B, obs_trA[:, 3:13])
for r, j in ((0, 1), (1, 9)):
    mt, mr = np.median(pcT[..., j]), np.median(pcR[..., j])
    print(f'r{r} early t3-12 shoulder pre-clip under B: target median {mt:.4f}, train median {mr:.4f}, mean of both {(mt + mr) / 2:.4f}, min {min(mt, mr):.4f} | '
          f'target p10/p25 {np.percentile(pcT[..., j], 10):.3f}/{np.percentile(pcT[..., j], 25):.3f} train p10/p25 {np.percentile(pcR[..., j], 10):.3f}/{np.percentile(pcR[..., j], 25):.3f} | '
          f'per-episode-median: target min {np.median(pcT[..., j], 1).min():.3f} p25 {np.percentile(np.median(pcT[..., j], 1), 25):.3f}; train p10 {np.percentile(np.median(pcR[..., j], 1), 10):.3f} p25 {np.percentile(np.median(pcR[..., j], 1), 25):.3f}')
# other windows
for (a_, b_) in [(0, 13), (3, 10), (0, 10), (5, 15), (3, 16), (0, 16), (3, 20)]:
    pT = pre_sh(W_B, obs_tgA[:, a_:b_]); pR = pre_sh(W_B, obs_trA[:, a_:b_])
    print(f'  window t{a_}-{b_-1}: r1 target median {np.median(pT[..., 9]):.4f} train median {np.median(pR[..., 9]):.4f} mean {(np.median(pT[..., 9]) + np.median(pR[..., 9])) / 2:.4f} | r0 target {np.median(pT[..., 1]):.4f} train {np.median(pR[..., 1]):.4f}')
# by yaw (train) for r1
ep_med = np.median(pcR[..., 9], 1)
print('r1 train per-episode early median by yaw bin:', ' '.join('[%+d,%+d) %.2f' % (a_, b_, np.median(ep_med[(yy >= a_) & (yy < b_)])) for a_, b_ in bins_y))
print('r1 low-yaw (yaw<20) train median', np.median(pcR[yy < 20][..., 9]), '| yaw<0', np.median(pcR[yy < 0][..., 9]), '| yaw<40', np.median(pcR[yy < 40][..., 9]))
print('G_FINAL', G_FINAL, 'ratio r1 to gamB', G_FINAL[1] / gamB[1], 'gsh', float(gsh), 'gsh*gamB1', float(gsh) * gamB[1], 'gamB1/mult', gamB[1] / mult, 'g_tcal1', g_tcal[1])
```