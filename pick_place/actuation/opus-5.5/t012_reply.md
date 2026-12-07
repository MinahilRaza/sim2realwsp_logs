HYPOTHESIS: The 2-step action delay turns the policy's self-referential feedback through the fast derivative inputs (joint_acc, joint_vel, gripper_qvel), which in training reflects its own previous action and produces a harmless period-2 dither, into a slow, large limit cycle (period about 6-8 steps), because these signals now reflect the action from 3 steps ago. The arm sways into the carton and the gripper opens and closes.

The attribution result changes the picture. How the action changes over 2 steps is explained almost entirely by joint_vel, joint_acc and gripper_qvel (each 10-40% per dimension), and hardly at all by any position input (≤ 3%), in both environments. So the policy's step-to-step dynamics run through derivative feedback, not position error. joint_acc at the end of a step encodes the joint-impedance error, kp·(goal - q), i.e. the last action applied. In training that is a[t-1], which gives the observed chatter (flip rate 0.95 per step late in the episode). In the target it is a[t-3], which predicts an oscillation period of about 6-8 steps, matching the flip rate of about 0.25 and the gripper cycle. To test this, I'll compute action autocorrelations at lags 1-8 in both environments, and the correlation of a[t] with the applied command implied by joint_acc. A strongly negative lag-1 autocorrelation in training, versus negative correlation at lags 3-4 and a slow oscillation in the target, would confirm the self-feedback mechanism.

```python
def acf(act, sl, maxlag=8):
    a = act[:, sl, :]; a = a - a.mean(1, keepdims=True)
    out=[]
    for k in range(1, maxlag+1):
        num = (a[:, k:]*a[:, :-k]).sum((0,1)); den = (a*a).sum((0,1))
        out.append(num/den)
    return np.array(out)
for name, sl in [('20-60',slice(20,60)),('60-200',slice(60,200)),('200-500',slice(200,500))]:
    print(name, 'TRAIN acf lags1-8 (rows) x dims'); print(acf(act_tr[:20], sl).round(2))
    print(name, 'TARGET'); print(acf(act_tg, sl).round(2))
```