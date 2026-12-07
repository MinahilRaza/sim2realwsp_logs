HYPOTHESIS: The target handle resists turning (lags at contact), the policy reacts to the lag — through inputs that change immediately at contact (joint_acc, joint_vel, handle_to_eef) — with different arm/gripper commands, which puts the eef at the lever tip (x-overshoot) with the fingers closing, and the push then collapses because the policy conditions its push on an open gripper and a training-like eef-lever offset.

The gripper is not a simple integrator of a7 in training (correlation 0.5; fingers stay fully open at 0.040 during the turn despite mostly positive a7, so in training they are mechanically held open by the lever), whereas in the target the fingers follow the commands and close (correlation 0.93), i.e. the lever is no longer between the fingers there. Opening in training is done by pushing the lever down and the door swings (hinge 0.06→0.40 over 2 s) with the eef 3–4 cm from the handle, so no grasp is needed; 33% of successful training episodes even have fingers <0.02 late on. Now I localize the very first deviation of the policy's actions after contact (steps t0..t0+8 in each matched pair) with group-swap counterfactuals: which input group explains the action change at the moment the handle fails to move? If it is joint_acc/joint_vel (fast, noisy signals), damping those input pathways could keep the policy executing its training-like push despite the lag; if it is handle_qpos/h2e, the policy genuinely reacts to the lever not moving.

```python
tg_list=[]; tr_list=[]; info=[]
for e in range(20):
    d=np.abs(Otr[e]-Otg[e]).max(axis=1); t0=int(np.argmax(d>1e-4))
    if t0<35 or t0>60: continue   # contact-time divergence only
    for t in range(t0, t0+10):
        tg_list.append(Otg[e,t]); tr_list.append(Otr[e,t]); info.append((e,t))
Qtg=np.array(tg_list); Qtr=np.array(tr_list); print('contact-window pairs', len(Qtg), 'episodes', sorted(set(i[0] for i in info)))
atg=policy_act(W,Qtg); atr=policy_act(W,Qtr)
print('mean |a_tg - a_tr| per action:', np.abs(atg-atr).mean(0).round(2), ' total %.2f'%np.abs(atg-atr).mean())
print('--- replace ONE group in target obs by train value: resulting mean |a - a_tr| ---')
for g,sl in groups.items():
    X=Qtg.copy(); X[:,sl]=Qtr[:,sl]; a=policy_act(W,X); print(f'{g:14s} {np.abs(a-atr).mean():.3f}   a7 diff {np.abs(a[:,7]-atr[:,7]).mean():.2f}')
print('--- keep ONLY one group at target value ---')
for g,sl in groups.items():
    X=Qtr.copy(); X[:,sl]=Qtg[:,sl]; a=policy_act(W,X); print(f'{g:14s} {np.abs(a-atr).mean():.3f}   a7 diff {np.abs(a[:,7]-atr[:,7]).mean():.2f}')
print('normalised |diff| per group in this window:')
for g,sl in groups.items(): print(f'{g:14s} {np.abs(normalize(Qtg)[:,sl]-normalize(Qtr)[:,sl]).mean():.2f}')
```