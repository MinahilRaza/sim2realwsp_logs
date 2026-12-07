HYPOTHESIS: the policy has an inherent deadlock ("fingers closed, cube on table ~5 cm below, keep closing, arm static") that already causes most training failures; the target's stiff, non-impaling contact makes cube loss and awkward wedged grasps far more frequent, so this deadlock (and the wedged one-finger variant) is reached much more often.

The 2D table shows a large training cluster (657 samples) at d ≈ 5–6 cm, eef z 0.87–0.89, fingers closed, with P(close) = 0.93 — exactly the target ep15 deadlock, so the deadlock is a pre-existing flaw of the policy that the training environment rarely triggers. I will verify this by classifying the 9 training failures (final state: finger separation, d, eef z, cube z, whether the cube was ever lifted) and compare to the target failures; if training failures are the same deadlocks, a fix that resolves them should improve both environments and is clearly addressing the cause rather than individual target episodes.

```python
fails = np.where(~tr['success'])[0]
print('train failures:', fails)
for i in fails:
    O=otr[i]; s=tr['is_success'][i]
    t = 499; o=O[t]
    print(f'ep{i} ret={tr["episode_return"][i]:.0f} ever_lifted={s.any()} n_lift={s.sum()} final: sep={o[56]-o[57]:.4f} g={o[56:58].round(4)} d={np.linalg.norm(o[7:10]):.3f} eef z={o[47]:.3f} cube z={o[2]:.3f} a_grip_mean_last100={A_tr[i,400:,7].mean():.2f} arm_act_absmean={np.abs(A_tr[i,400:,:7]).mean():.2f}')
    # when did it enter the final static state? find last time d changed by > 5mm
    dd = np.linalg.norm(O[:,7:10],axis=1); 
    tlast = np.where(np.abs(dd-dd[-1])>0.005)[0]; print('     last step with d differing >5mm from final:', tlast[-1] if len(tlast) else None, ' transitions', np.where(np.diff(s.astype(int))!=0)[0]+1)
```