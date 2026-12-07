HYPOTHESIS: The target cube is about 17% larger and 4.8 times heavier; three effects of modest size add up to a hover about 1 cm lower: the heavier load against the policy's finite-gain height feedback (about 3 mm), the policy's posture following the wider finger opening (0.37 mm lower per mm of opening, 2.6 mm for a face grasp and 10 mm for a corner-to-corner grasp), and the cube sitting about 3 mm lower in the fingers; this leaves the cube at the edge of the 0.84 m success height, most of all in corner-to-corner grasps; a finger collision with the larger cube during descent is a secondary failure.

Unit 125 is the cleanest grasp-mode signal. During the reach after step 15 it averages -0.97 (training) and -0.99 (target), and during carrying it is on at 90-100% in every target episode, with the four low-hover episodes at 90-95%. It stays off during the stalled grasp in target episode 10 and switches on as the lift starts, which is the behaviour wanted from a load signal. Adding unit 64 or more units makes the gate weaker in exactly the low-hover episodes (down to 75-87%), so they add noise more than redundancy. Before attaching anything to unit 125 I want to see what it already does at the output: if its existing output weights already push the lifting joints upward, then strengthening that drive is an adjustment of how strongly the policy acts in grasp mode, and not a new pathway. I will print the output weights of units 125 and 64, their projection on the lift direction, and rank all second-layer units by how much lift command they contribute in carrying compared with reaching.

```python
W2o = W['W2']; b2o = W['b2']
print('W2[:, 125] =', W2o[:, 125].round(3), ' lift projection Jz.W2[:7,125] = %.4f' % (Jz @ W2o[:7, 125]))
print('W2[:, 64]  =', W2o[:, 64].round(3), ' lift projection Jz.W2[:7,64]  = %.4f' % (Jz @ W2o[:7, 64]))
print('load direction d_load =', d_load.round(4), ' lift cmd of d_load = %.4f' % (Jz @ d_load))
cosang = (W2o[:7, 125] @ d_load) / np.linalg.norm(W2o[:7, 125]) / np.linalg.norm(d_load)
print('cosine between W2[:7,125] and d_load: %.3f ; component of W2[:7,125] along unit d_load: %.4f (|d_load| = %.4f)' % (cosang, W2o[:7, 125] @ d_load / np.linalg.norm(d_load), np.linalg.norm(d_load)))
print('typical |W2| entry: mean abs %.4f, column norm mean %.3f, col 125 norm %.3f' % (np.abs(W2o).mean(), np.linalg.norm(W2o, axis=0).mean(), np.linalg.norm(W2o[:, 125])))

# contribution of every h1 unit to the lift command: carry vs reach (pre-clip linear decomposition)
liftw = Jz @ W2o[:7]                       # [256] lift command per unit activation
mc_tr = h1_tr[ph_tr[3]].mean(0); mr_tr = h1_tr[ph_tr[0]].mean(0)
mc_tg = h1_tg[ph_tg[3]].mean(0); mr_tg = h1_tg[ph_tg[0]].mean(0)
contrib_carry = liftw * mc_tr; contrib_reach = liftw * mr_tr
dcon = contrib_carry - contrib_reach
print('\npre-clip lift command: carry (train) %.4f, reach (train) %.4f ; bias part %.4f' % (contrib_carry.sum() + Jz @ b2o[:7], contrib_reach.sum() + Jz @ b2o[:7], Jz @ b2o[:7]))
order = np.argsort(-np.abs(dcon))[:15]
print('units with largest change in lift contribution between carry and reach:')
print('   u    liftw   h1_carry_tr h1_carry_tg h1_reach   d_contrib')
for u in order:
    print('  %3d  %+.4f   %+.3f      %+.3f      %+.3f    %+.4f' % (u, liftw[u], mc_tr[u], mc_tg[u], mr_tr[u], dcon[u]))
print('rank of unit 125 by |d_contrib|: %d ; of unit 64: %d' % (list(np.argsort(-np.abs(dcon))).index(125) + 1, list(np.argsort(-np.abs(dcon))).index(64) + 1))
print('sum of d_contrib over all units: %.4f' % dcon.sum())
```