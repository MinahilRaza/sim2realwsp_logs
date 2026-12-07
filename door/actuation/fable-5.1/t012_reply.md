HYPOTHESIS: In the target, weaker joint stiffness plus 2-step latency lets contact forces during the handle turn drift the arm's posture/eef orientation beyond the training range; hidden units that the policy learned as "door is opening, pull now" cues fire on this posture and suppress joint-1 effort before the latch is released, so the handle stalls.

The gripper analysis shows a delay-induced slow limit cycle in the target (a[7] lag-1 autocorrelation +0.65 vs −0.37 in training, fingers wandering between −0.021 and −0.037), but the mean finger position is the same in both environments, so a looser grip is at most a secondary contributor; the posture drift (joint 2 drifting negative while the policy already commands a[2] ≈ +1) looks like compliance under contact. The decisive internal fact is that the drifted posture suppresses a[1]. I will now decompose a[1] across hidden units: which h1 units account for the a[1] difference between training turn-phase observations and target stall observations, which h0 units feed them, and which inputs drive those h0 units (joint angles, quaternions, hinge, handle). If a few units carry a posture-based "pull phase" signal, I can edit them to key on the real phase cues (hinge_qpos/handle_qpos) instead.

```python
x_tr, p0_tr, h0_tr, p1_tr, h1_tr, out_tr = policy_forward(W, O_tr[m_tr])
x_tg, p0_tg, h0_tg, p1_tg, h1_tg, out_tg = policy_forward(W, O_tg[m_tg])
print('out a1 train %.2f target %.2f' % (out_tr[:, 1].mean(), out_tg[:, 1].mean()))
W2 = W['W2']; W1 = W['W1']; W0 = W['W0']
contrib1 = W2[1] * (h1_tg.mean(0) - h1_tr.mean(0))
ordr = np.argsort(contrib1)
print('total diff via h1:', contrib1.sum().round(3))
print('top negative contributors (unit, contrib, h1 train mean, h1 target mean, W2[1,k]):')
for k in ordr[:12]:
    print(k, contrib1[k].round(3), h1_tr[:, k].mean().round(2), h1_tg[:, k].mean().round(2), W2[1, k].round(3), ' W2[0,k]', W2[0,k].round(3))
print('cumulative of top 12:', contrib1[ordr[:12]].sum().round(3), ' top 25:', contrib1[ordr[:25]].sum().round(3))
# same decomposition for a0
contrib0 = W2[0] * (h1_tg.mean(0) - h1_tr.mean(0)); o0 = np.argsort(contrib0)
print('a0 total diff', contrib0.sum().round(3), 'top units', o0[:10], contrib0[o0[:10]].round(3))
```