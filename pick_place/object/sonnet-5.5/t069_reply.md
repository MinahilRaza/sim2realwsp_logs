HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. Gripper chatter that narrows the finger gap next to the shorter carton adds bump-triggered early closes. The gate holds the fingers fully open until 2 cm below the top, which addresses both.

The robustness checks support keeping the saved edit unchanged.
- **Collateral is negligible.** The folded units change arm actions by 0.012–0.023 on average. The policy's own step-to-step arm action change is 0.94 on average (median 0.65), so the collateral is about 2% of the natural jitter.
- **Repurposing 137 and 229 gains nothing**, so units 88 and 222 stay.
- **s0 behaves smoothly.** The release band moves with it: s0 = −1.5 cm gives closes at −1.7 to −3.1 cm, and s0 = −2.5 cm gives −2.6 to −3.1 cm. The chosen −2 cm sits between the gable boundary (failures at s ≥ −1.3 cm) and the palm stop.

One closed-loop side effect remains unchecked. Because the gate forces the fingers fully open during the whole approach, the network will see open-finger inputs (gripper position ±0.04, zero velocity) where it originally saw chattering, partly closed fingers. I will measure how much that changes the arm's intended motion during the approach (s > +2 cm, before the first grasp), relative to the recorded finger state, in both environments. A change that is small next to the natural action jitter means the approach and xy alignment should be unaffected.

```python
appr = pre_all & (S_all>0.02) & (allX[:,O['milk_pos'].start+1]<0)
Xa_ = allX[appr]; Xo_ = Xa_.copy(); Xo_[:,O['gripper_qpos']] = np.array([0.04,-0.04]); Xo_[:,O['gripper_qvel']] = 0.0
a_rec = np.clip(policy_forward(WG, Xa_)[-1],-1,1); a_opn = np.clip(policy_forward(WG, Xo_)[-1],-1,1)
qa = Xa_[:,O['joint_pos']]
ddp_ = (dp_q(qa, a_opn) - dp_q(qa, a_rec))*1e3
env_mask = np.where(appr)[0] < ntr_
fw_rec = Xa_[:,ig0]-Xa_[:,ig0+1]
for nm_, m_ in [('tr', env_mask), ('tg', ~env_mask)]:
    print(f'{nm_}: approach states n={m_.sum()}, recorded fw median {np.median(fw_rec[m_]):.3f} (frac <0.075: {np.mean(fw_rec[m_]<0.075):.2f}); arm |da| mean {np.abs(a_opn-a_rec)[m_,:7].mean():.3f}; '
          f'intended dp diff signed mean (mm) {ddp_[m_].mean(0).round(2)}, rms {np.sqrt((ddp_[m_]**2).sum(1).mean()):.2f}; rms intended |dp| {np.sqrt((dp_q(qa[m_], a_rec[m_])**2).sum(1).mean())*1e3:.1f}')
```