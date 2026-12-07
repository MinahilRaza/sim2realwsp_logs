HYPOTHESIS: The network times the lift on robot0's finger velocity (lifts when the fingers appear to have stopped); the target's half-speed robot0 gripper makes slowly closing fingers look stopped, so the lift starts 4-6 steps before the fingers reach the handle; scaling the network's reading of robot0 finger velocity by ~1.8-2 should restore the training timing.

Averaged over the closing window, the target's pre-contact lift output (0.35) is brought down to the training level (−0.27) at k ≈ 2-2.5, while training actions change little (mean |Δa| ≤ 0.06 before closing, ≤ 0.017 after; 1.7-3% of steps change by > 0.2). The decisive region is the last ~6 steps before contact where the original policy's lift output rose to 2-4 in the target. I now plot/print the lift output aligned to the contact step (−10…+5) for the target with k = 1, 1.8, 2.0, 2.5 and for training with k = 1 (the reference), and the per-step traces for seeds 65/72/79. The edit works if the aligned target profile with k ≈ 2 matches the training reference (low until contact, then high).

```python
def aligned_profile(obs, T, Wk, lo=-10, hi=6):
    prof=[]
    for e in range(obs.shape[0]):
        c=int(T.close0[e]); ct=contact_step(obs,e,T)
        if c<0 or ct<0 or ct-c<4 or ct+hi>499: continue
        lp=lift_proj(act(Wk,obs[e][ct+lo:ct+hi]))[:,0]
        # mask steps before close command
        lp=np.where(np.arange(ct+lo,ct+hi)>=c, lp, np.nan); prof.append(lp)
    return np.nanmean(np.array(prof),0), len(prof)
ref,n=aligned_profile(tr['obs'],T_tr,W); print('steps rel. to contact:', np.arange(-10,6))
print('TRAIN k=1   ', ref.round(2), n)
for k in [1.0,1.5,1.8,2.0,2.5,3.0]:
    p,n=aligned_profile(tg['obs'],T_tg,edit_qvel(k)); print(f'TARGET k={k:3.1f}', p.round(2), n)
print('TRAIN k=2.0 ', aligned_profile(tr['obs'],T_tr,edit_qvel(2.0))[0].round(2))
print('TRAIN k=2.5 ', aligned_profile(tr['obs'],T_tr,edit_qvel(2.5))[0].round(2))
for s in [65,72,79]:
    j=list(seeds_tg).index(s); ct=contact_step(tg['obs'],j,T_tg); c=int(T_tg.close0[j])
    print(f'seed {s} target, close0={c}, contact={ct}: step q qvel | lift proj k=1, 1.8, 2.0, 2.5 | joint1 action k=1, 2.0')
    o=tg['obs'][j][c-2:ct+5]
    L={k:lift_proj(act(edit_qvel(k),o))[:,0] for k in [1,1.8,2.0,2.5]}; A1={k:act(edit_qvel(k),o)[:,1] for k in [1,2.0]}
    for i,t in enumerate(range(c-2,ct+5)):
        print(f"{t:4d} {fld(o,'robot0_gripper_qpos')[i,0]:.4f} {fld(o,'robot0_gripper_qvel')[i,0]:7.4f} | {L[1][i]:5.2f} {L[1.8][i]:5.2f} {L[2.0][i]:5.2f} {L[2.5][i]:5.2f} | {A1[1][i]:5.2f} {A1[2.0][i]:5.2f}")
```