HYPOTHESIS: the target gripper actuates ~3x more slowly; the policy's arm transitions (carry after closing, drift/back-off after opening) are timed by the arm/carton configuration and barely by the finger state, so the fingers are still open when the arm carries off (toppled carton) and still closed when the arm drifts past the drop point (carton released outside the compartment, seed 17 fell to z=0.02).

Seed 17 shows the second failure mode: the open command came at step ~206 with the carton inside the compartment, but the slow fingers released it only at ~220 while the arm kept drifting in −x, so it fell out of the bin. Both modes are the same cause (arm timing not waiting for the fingers), so I now test whether the network already has a weak "finger-state → arm" dependence I could amplify through the gripper_qpos/qvel input columns: I apply counterfactual finger states to training carry/lift observations, and amplify the W0 columns 60-63 by factors 2-5 on target observations around the missed grasp to see if the carry command is delayed.

```python
ph_tr = tr['phases']; ph_tg = tg['phases']
obs_f = tr['obs']
# training steps where lift holds (carrying), fingers closed
mask = ph_tr[:,:,2] & ~ph_tr[:,:,3]
sel = np.argwhere(mask)[::7]
o = obs_f[sel[:,0], sel[:,1]]
a0 = policy_act(W, o)
o_open = o.copy(); o_open[:,60]=0.035; o_open[:,61]=-0.035
a1 = policy_act(W, o_open)
print('n', len(o), 'lift-phase: mean |da| when fingers reported open:', np.abs(a1-a0).mean(axis=0).round(3))
print('   mean arm action orig', a0[:,:7].mean(axis=0).round(2), '\n   mean arm action open ', a1[:,:7].mean(axis=0).round(2))
print('   mean |arm| orig', np.abs(a0[:,:7]).mean().round(3), ' open', np.abs(a1[:,:7]).mean().round(3))
# amplify gripper input columns
def scaled_W(k, cols=(60,61,62,63)):
    W2_ = {n: W[n].copy() for n in W}
    W2_['W0'][:, list(cols)] *= k
    return W2_
print('\nTarget seed 0, arm actions with gq/gv input gain k')
for t in [76, 80, 84, 88]:
    print('t',t, 'gq', O_tg[0,t,60].round(4))
    for k in [1, 2, 3, 5]:
        print('   k',k, policy_act(scaled_W(k), O_tg[0,t]).round(2))
```