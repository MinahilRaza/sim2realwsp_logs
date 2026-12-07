HYPOTHESIS: the target gripper closes ~3x more slowly (finger speed ≈0.021 m/s vs ≈0.06 m/s), so when the policy — which starts carrying ~8 steps after commanding the close, as suffices in training — moves the arm, the fingers are still open, the carton is dragged and knocked over, and the subsequent retries fail on the toppled carton.

In seed 0 the close command comes at step 72 in both environments; in training the fingers hold the carton by step 80 (gq 0.015→0.018) and the arm moves off at 84, whereas in the target the fingers are still at 0.033 at step 80 when the arm begins to move, the carton is dragged (y −0.323→−0.276) and falls over (z 0.838 at step 96). To design a fix I need to know what the network uses to decide when to start carrying: I will do counterfactual forward passes on recorded target observations around the missed grasp (setting gripper_qpos/qvel to the "closed" values) and on training observations during the carry (setting them to "open" values) to see whether the arm action depends on the finger state at all.

```python
W = current_weights()
def act(obs): return policy_act(W, obs)
# finger closing speed under sustained command, unloaded: steps where |cmd|=1 for previous 3 steps and gq between 0.025 and 0.038
def finger_speed(O, A):
    v=[]
    for e in range(O.shape[0]):
        for t in range(3, 499):
            if (A[e,t-3:t+1,7] > 0.9).all() and 0.028 < O[e,t,60] < 0.038 and 0.028 < O[e,t+1,60]:
                v.append(O[e,t+1,60]-O[e,t,60])
    v=np.array(v); return np.median(v)*20, len(v)
print('closing finger speed (m/s) train', finger_speed(tr['obs'], tr['actions']), 'target', finger_speed(tg['obs'], tg['actions']))
# counterfactual: target seed 0 steps 74..96, set gripper_qpos to closed-on-carton (0.018,-0.018), qvel 0
e=0
print('\nTarget seed 0: original action vs counterfactual with fingers reported closed')
for t in range(72, 100, 4):
    o = O_tg[e,t].copy(); a0 = act(o)
    o2 = o.copy(); o2[60]=0.018; o2[61]=-0.018; o2[62]=0; o2[63]=0
    a1 = act(o2)
    print(t, 'orig', a0, '\n    cf  ', a1)
```