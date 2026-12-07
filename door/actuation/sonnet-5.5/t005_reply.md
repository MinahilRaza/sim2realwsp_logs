HYPOTHESIS: the target has a latency somewhere in the loop (actions applied late, or observations delayed), because at step 0 the arm does not move at all although the action is identical, and the gripper only starts closing around step 3.

The joint displacement after the first action is exactly zero in the target, and the gain builds up slowly (0, 0, 0.03, 0.07, 0.10 against 0.05, 0.11, 0.14, 0.15 in training). That is the signature of a delay (or lag). I need to tell apart an action delay from an observation delay. I can do that with the recorded rewards, which come from the true state after each step: I'll recompute the reward from the observations at different time offsets and see which offset matches. I'll also look at dq against the lagged actions.

```python
def rew_from_obs(O):
    d = np.linalg.norm(O[:,:,10:13], axis=2)
    reach = 0.25*(1-np.tanh(10*d))
    turn = np.minimum(0.25, 0.25*np.abs(O[:,:,13])/(np.pi/2))
    r = reach+turn
    r = np.where(O[:,:,6]>0.3, 1.0, r)
    return r
for nm, D in [('train', tr), ('target', tg)]:
    O = D['obs']; R = D['rewards']
    rc = rew_from_obs(O)
    print(nm)
    for off in [0,1,2,3,4]:
        # reward[t] vs rc[t+off]
        T = 500-off
        err = np.abs(R[:,:T]-rc[:,off:off+T])[:, :400].mean()
        print('  offset', off, 'mean abs err', round(err,5))
# detail: dq across first steps for target and train
np.set_printoptions(linewidth=200, suppress=True)
print('target dq j0 per step, ep0..2')
for e in range(3):
    print('tg', np.round(q_tg[e,1:10,0]-q_tg[e,:9,0],4), 'a', np.round(A_tg[e,:9,0],2))
    print('tr', np.round(q_tr[e,1:10,0]-q_tr[e,:9,0],4), 'a', np.round(A_tr[e,:9,0],2))
```