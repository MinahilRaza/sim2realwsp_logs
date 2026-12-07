HYPOTHESIS: The target corrupts only the carton-position observation (constant world bias b ≈ (+1.49, +1.50, 0) cm plus about 3 mm white noise, in milk_pos and milk_to_eef_pos). The milk_to_eef_pos pathway carries most of the damage, so the policy aims its grasp at a phantom carton.

Applying the exact target-sensor model to all 100 training rollouts, the bias changes the pre-grasp joint actions by 0.095 on average (|Δa| in action units). That is about 7 times more than the bias through milk_pos alone (0.012), and the milk_to_eef_pos bias alone accounts for almost all of it (0.087). The 3 mm noise alone causes only 0.017, so the bias is the main problem. Before designing the correction, I want to rule out other target differences that my comparison could have missed. First, whether milk_quat and milk_to_eef_quat are also noisy at rest (they were identical at step 0). Second, whether the arm's response to actions is unchanged, by comparing how well joint_pos[t+1] − joint_pos[t] is predicted from the action in training versus target during the contact-free first 40 steps. Matching residuals would confirm that the physics is unchanged and the observation corruption is the only difference.

```python
for k in ['milk_quat','milk_to_eef_quat']:
    s=F[k]
    print(k, 'rest std train', o_tr[:,5:30,s].std(1).mean(0).round(5), 'target', o_tg[:,5:30,s].std(1).mean(0).round(5))
# dynamics check: per-joint linear model dq[t] = alpha*a[t] + beta*qd[t] + gamma*qd[t-1]... fit on train early steps, evaluate both
from sklearn.linear_model import LinearRegression
def feats(O,A,T0=2,T1=40):
    X=[];Y=[]
    for e in range(O.shape[0]):
        for t in range(T0,T1):
            X.append(np.concatenate([A[e,t,:7], O[e,t,F['joint_vel']], A[e,t-1,:7], O[e,t,F['joint_pos']]]))
            Y.append(O[e,t+1,F['joint_pos']]-O[e,t,F['joint_pos']])
    return np.array(X), np.array(Y)
Xtr,Ytr = feats(Otr, Atr); Xtg,Ytg = feats(o_tg, a_tg)
m = LinearRegression().fit(Xtr,Ytr)
print('dyn model resid rms train', np.sqrt(((m.predict(Xtr)-Ytr)**2).mean(0)).round(6))
print('dyn model resid rms target', np.sqrt(((m.predict(Xtg)-Ytg)**2).mean(0)).round(6))
# gripper closing dynamics: gripper_qpos change vs gripper command
def gfeats(O,A,T0=2,T1=40):
    X=[];Y=[]
    for e in range(O.shape[0]):
        for t in range(T0,T1):
            X.append(np.concatenate([A[e,t,7:8], O[e,t,F['gripper_qpos']], O[e,t,F['gripper_qvel']]])); Y.append(O[e,t+1,F['gripper_qpos']]-O[e,t,F['gripper_qpos']])
    return np.array(X), np.array(Y)
gX,gY = gfeats(Otr,Atr); gXt,gYt = gfeats(o_tg,a_tg)
mg = LinearRegression().fit(gX,gY)
print('gripper model resid train', np.sqrt(((mg.predict(gX)-gY)**2).mean(0)), 'target', np.sqrt(((mg.predict(gXt)-gYt)**2).mean(0)))
```