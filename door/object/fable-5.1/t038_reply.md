HYPOTHESIS: the policy uses its free finger (finger 2 = its own gripper target read back through obs 61) as a phase memory; in the target the lagging spring-loaded lever shifts the hand slightly ahead of the lever tip and the gripper set-point toward closed, so this memory drifts into "pull" while the handle is only ~1 rad turned, the push collapses and the handle springs back.

The arm's approach actions depend strongly on the fingers being closed (a[3] −0.36 → +0.56 if the fingers were open), so any fix must keep the approach-phase closing (p ≈ 0.9 in steps 12-25) and ideally the pull-phase closing, while moving the turn-phase gripper set-point toward open; a constant a7 shift cannot do all three because the finger-position feedback (−0.33 a7 per cm) is strong. I will therefore look for a phase-specific route inside the network: hidden units in h1 that are consistently saturated with one sign during the turn (in both environments) and with the opposite sign in the approach and pull phases, which would let a single W2[7,j] weight change bias the gripper toward open only while turning.

```python
sets2={'tr_appr':o_tr[appr_tr][::3],'tr_turn':Xt,'tg_turn':Xg,'tr_pull':o_tr[pull_tr][::3],'tg_pull':o_tg[(o_tg[:,:,6]>0.1)], 'tr_early':o_tr[:,0:12].reshape(-1,64)}
H={k:hidden(W,v)[1] for k,v in sets2.items()}
M=np.array([H[k].mean(0) for k in sets2]); S=np.array([H[k].std(0) for k in sets2])
names=list(sets2.keys())
# score: turn units negative in both envs (<-0.7) and positive in appr/pull (>0.5)? consider both polarities
for sign in [1,-1]:
    sc = sign*np.minimum(M[1],M[2])  # turn activation (both envs) in this polarity
    ok = (sign*M[1]>0.6)&(sign*M[2]>0.6)&(-sign*M[0]>0.3)&(-sign*M[3]>0.3)
    print(f"polarity {sign}: units with turn>0.6 both envs and appr,pull<-0.3 (opposite):", np.where(ok)[0])
    for j in np.where(ok)[0]:
        print(f"   unit {j}: means", dict(zip(names, M[:,j].round(2))), "stds turn", S[1,j].round(2), S[2,j].round(2), " W2[:,j]", W2[:,j].round(3))
```