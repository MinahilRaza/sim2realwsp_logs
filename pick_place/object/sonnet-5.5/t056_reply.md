HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. A gate referenced to the carton top, holding the gripper open until the hand is about 2 cm below the top (while the carton is in the start bin), fixes the cause.

The closing dynamics give s0 directly:
- The clamp follows the close onset by a median of 3 steps in training and 5 in target.
- During that time the hand sinks about 0.4–1.2 cm, at 2–3 mm per step.
- A release at s0 = −2 cm therefore predicts clamps at about −2.5 to −3.2 cm. That band succeeds 98% in training, and all target clamps below −1.9 cm succeeded.
- Training episodes whose close began below −2 cm succeed 91% (55 episodes), with clamps at a median of −2.8 cm.

The gate only blocks closing; it does not cause it. So the remaining question is whether the policy closes on its own once the hand is below the threshold with the fingers open. I will measure, in recorded pre-grasp states with an upright carton, open fingers and s in [−4.5, −2] cm, how often the policy commands close. I will also check whether any recorded gripper pre-activation in gate-on states exceeds 6, which would make K = 6 and K = 8 behave differently. Finally I will check the few held-phase flips. If the policy reliably closes below −2 cm, the gate leads to body-level clamps.

```python
preO = policy_forward(Worig, allX)[-1][:,7]           # original gripper pre-activation (unclipped)
fw_all = allX[:,ig0]-allX[:,ig0+1]
pre_all = np.concatenate([Mtr[0],Mtg[0]]); held_all = np.concatenate([Mtr[1],Mtg[1]])
upright = allX[:,imz] > 0.855
for env_,sl_ in [('tr',slice(0,ntr_)),('tg',slice(ntr_,None))]:
    for lo,hi in [(-0.045,-0.035),(-0.035,-0.025),(-0.025,-0.02),(-0.02,-0.01)]:
        m = pre_all[sl_]&upright[sl_]&(fw_all[sl_]>0.065)&(S_all[sl_]>lo)&(S_all[sl_]<=hi)
        print(f'{env_} s in ({lo},{hi}] open-finger pre-grasp states n={m.sum():4d}  P(close cmd)={np.mean(preO[sl_][m]>0):.2f}  median g_pre={np.median(preO[sl_][m]) if m.any() else np.nan:.2f}')
gate_on = (S_all>-0.02)&(allX[:,O['milk_pos'].start+1]<0)
print('max g_pre in gate-on pre-grasp states:', preO[pre_all&gate_on].max().round(2), ' #>6:', (preO[pre_all&gate_on]>6).sum(), ' #>3.5:', (preO[pre_all&gate_on]>3.5).sum())
hf = held_all&gate_on&(base_a[:,7]>0)
print('held-phase states with gate on & orig closing:', hf.sum(), ' s pct', np.percentile(S_all[hf],[0,50,100]).round(3) if hf.any() else None, ' lifted (mz>z0+0.01) frac', np.mean(allX[hf,imz] > np.where(np.arange(60000)[hf]<ntr_, 0.881, 0.862)+0.01).round(2))
```