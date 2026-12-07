HYPOTHESIS: the policy's relay-like feedback on velocities/accelerations of the redundant joints 0/2/4/5/6 becomes a slow large limit cycle in the half-gain target plant, contaminating a[7] (early close votes, hold-phase open votes) and the wrist pose; the slower joint-1/3 descent velocity is also read as the pre-grasp slowdown.

The variant "zero v and acc inputs of joints 0/2/4/5/6, scale perceived v1/v3 by 1/0.71" keeps the policy's legitimate arrival cue (acc1/acc3) while removing the dither pathways: open-loop it restores the target's premature close-vote profile to the training profile, cuts hold-phase open votes from 22% to 1%, and leaves lift/close/stop commands close to the original. Before saving I check the one closed-loop risk I can assess offline: with velocity/acceleration feedback removed, the redundant joints are controlled by position feedback only, so I estimate the policy's position gain ∂a_j/∂q_j (perturbing joint_pos together with its cos/sin encodings) at target hold and descent states and compare it with the stability bound implied by the plant's per-step response (≈0.11 rad per rad of command per step in the target), i.e. loop gain 0.05·0.11·K ≪ 2. If the gains are far below the bound, no new oscillation is expected.

```python
def pos_gain(O, j, eps=0.02):
    Op=O.copy(); Om=O.copy()
    for X,sgn in [(Op,1),(Om,-1)]:
        X[:,10+j]+=sgn*eps; X[:,17+j]=np.cos(X[:,10+j]); X[:,24+j]=np.sin(X[:,10+j])
    ap=policy_forward(W,Op)[5]; am=policy_forward(W,Om)[5]
    return (ap[:,j]-am[:,j])/(2*eps)
kw=V['A+A2+accR0']
for lab,O in [('target hold',S_tg_h[::3]),('target descent',S_tg_d[::2]),('train hold',S_tr_h[::10])]:
    Oe=apply_variant2(O,**kw)
    print(lab, 'K_j=da_j/dq_j (per rad), median/90pct:')
    for j in range(7):
        K=pos_gain(Oe,j); print('   joint %d: median %7.1f  p90 %7.1f  -> loop gain/step %.3f'%(j,np.median(K),np.percentile(np.abs(K),90),0.05*0.11*np.percentile(np.abs(K),90)))
```