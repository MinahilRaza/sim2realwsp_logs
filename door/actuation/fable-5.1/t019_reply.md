HYPOTHESIS: The policy infers "pull now" mainly from eef-orientation features whose normalisation makes them hypersensitive (σ = 0.015-0.03 for several quaternion components); in the target, compliant/latent actuation drifts the posture 3-7σ along the same direction the posture takes when pulling in training, so the policy switches to pull mode while the latch is still engaged.

The early-turn commands are the same in failing target episodes, successful target episodes and training (e.g. a[1] 0.97/0.98/0.91), so the faster drift in failures comes from the plant, not from different effort; what differs later is the posture-triggered mode switch. An attenuation of MAE ≈ 0.1 on training actions is below the policy's own step-to-step action change (0.15 in approach, 0.31 in turn), so a quaternion-pathway attenuation looks affordable. I will now print the full action vectors on the target stall observations for several attenuation strengths next to the training turn-phase reference and the training pull-phase reference, to confirm that the edited policy outputs the "keep turning" pattern (a[1] high, a[4] near 0) rather than a hybrid, and check the actions in the target release/open phases remain intact.

```python
ref_turn = A_tr[m_tr].mean(0); ref_pull = A_tr[pull].mean(0)
print('train turn (handle 1-1.25) ref :', ref_turn.round(2))
print('train pull (hinge .1-.3) ref  :', ref_pull.round(2))
print('target stall original         :', policy_act(W, Ost).mean(0).round(2))
for s in [0.5, 0.35, 0.25, 0.1, 0.0]:
    Wm = {k: v.copy() for k, v in W.items()}; Wm['W0'][:, 52:60] *= s
    a_st = policy_act(Wm, Ost)
    rel = policy_act(Wm, O_tg[pm_tg['release']]); rel0 = policy_act(W, O_tg[pm_tg['release']])
    opn = policy_act(Wm, O_tg[pm_tg['open']]); opn0 = policy_act(W, O_tg[pm_tg['open']])
    print(f'quats s={s:.2f} stall mean         :', a_st.mean(0).round(2), ' | frac a1>0.5: %.2f' % (a_st[:, 1] > 0.5).mean(), '| tg release MAE %.3f open MAE %.3f' % (np.abs(rel-rel0).mean(), np.abs(opn-opn0).mean()))
# per failing episode a1 at the stall for s=0.25
Wm = {k: v.copy() for k, v in W.items()}; Wm['W0'][:, 52:60] *= 0.25
for e in np.where(fail8)[0]:
    m = m_tg[e]; a = policy_act(Wm, O_tg[e, m]); a0 = policy_act(W, O_tg[e, m])
    print('ep', e, 'stall steps', m.sum(), 'orig a1 %.2f -> edited a1 %.2f ; a0 %.2f -> %.2f ; a4 %.2f -> %.2f' % (a0[:, 1].mean(), a[:, 1].mean(), a0[:, 0].mean(), a[:, 0].mean(), a0[:, 4].mean(), a[:, 4].mean()))
```