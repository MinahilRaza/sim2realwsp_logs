HYPOTHESIS: The constant +1 cm world-x offset of the target's handle_pos sensor is the cause of the extra failures: it shifts the gripper's x clearance at the handle down by about 1.1 cm into the collision/stall zone. Fix A (layer-0 re-calibration) removes it exactly, which should bring the target back to training-level success (≈94–95%).

The clearance model (logistic fit on 120 episodes, P = 0.5 at 0.98 cm clearance) predicts 95% target success for Fix A. An extra 2–3 mm margin would give 97–98%, but that relies on extrapolating to clearances above the observed maximum (0.037) for 4–6% of episodes. The gain is within the ±2–3 pp uncertainty of the 200-episode score, and it would be a tuned set point rather than a fix of the cause, so I'm keeping pure Fix A. Next I'll write the alternative Fix B (rebuild the handle reading from the clean door sensor plus the geometry model) as actual weights. I'll verify it equals the observation-transform version I scored, and report its numbers next to Fix A in both environments, so the comparison is made with real edited tensors. I'll also localise the bias pathway at unit level: apply Fix A's b0 shift to only the top-k hidden units and see how much of the systematic action error each subset removes. This tells me whether the handle-x signal is carried by a few units or is distributed.

```python
mu=NORM['obs_mean']
W0o=load_original('W0'); b0o=load_original('b0')
W0B=W0o.copy(); b0B=b0o.copy()
Wh=W0o[:,3:6]/sd[3:6]; We=W0o[:,10:13]/sd[10:13]
W0B[:,0:3]+=Wh*sd[0:3]; W0B[:,7:10]+=We*sd[7:10]
W0B[:,6]+=(Wh+We)@C[1]*sd[6]; W0B[:,13]+=(Wh+We)@C[2]*sd[13]
W0B[:,3:6]=0; W0B[:,10:13]=0
b0B=b0o + Wh@(mu[0:3]+C[0]+C[1]*mu[6]+C[2]*mu[13]-mu[3:6]) + We@(mu[7:10]+C[0]+C[1]*mu[6]+C[2]*mu[13]-mu[10:13])
WB={**W,'W0':W0B,'b0':b0B}
Ot=o_tg.reshape(-1,64)
print('Fix B weights == obs-transform version: max diff', np.abs(policy_act(WB,Ot)-policy_act(W,eff_obs(Ot,'B'))).max(), np.abs(policy_act(WB,Otr)-policy_act(W,eff_obs(Otr,'B'))).max())
# unit-level localisation of the bias pathway (target pre-contact states with known truth)
dpre_full = W0o@(delta/sd)
_,_,h0c,_,_,_=policy_forward(W,Oclean)
# downstream influence: |dpre| * mean(1-h0^2) * ||W1[:,u]|| as ranking
infl=np.abs(dpre_full)*(1-h0c**2).mean(0)*np.linalg.norm(W['W1'],axis=0)
order=np.argsort(-infl)
sys0=(policy_act(W,Otg_pre)-Ac).mean(0)
for k in [5,10,20,40,80,256]:
    b=b0o.copy(); u=order[:k]; b[u]-=dpre_full[u]
    s=(policy_act({**W,'b0':b},Otg_pre)-Ac).mean(0)
    print(f'top-{k:3d} units corrected: residual systematic error fraction (|a3|,|a7|,|a0|): {abs(s[3]/sys0[3]):.2f} {abs(s[7]/sys0[7]):.2f} {abs(s[0]/sys0[0]):.2f}')
print('top units', order[:10])
```