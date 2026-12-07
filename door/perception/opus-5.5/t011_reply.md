HYPOTHESIS: A constant world-frame +1 cm x bias on the target's handle_pos sensor (plus 3 mm white noise) shifts the policy's approach set point by about 1 cm. The gripper ends up only about 1.3 cm instead of about 2.4 cm on the −x side of the handle before sweeping in −y, collides with the handle and stalls.

The bias doesn't depend on door rotation (corr(by, angle) = −0.04, slope ≈ 0), so it is a fixed world-frame sensor offset. A constant correction in the input layer is therefore exact for every door placement. The data-fitted Jacobian (R² 0.96–0.999) and the joint-velocity regression show that motion is momentum-dominated. Steady-state joint velocity under a constant action should be about kp·0.05/kd ≈ 0.177·a rad/s, about 0.009·a rad per step. I'll verify that number from data with windowed averages, because I need it to turn action differences into Cartesian displacement. Then the causal counterfactual: on target approach states t=10–40, compare the actions with the bias removed from the inputs against the recorded ones, map Δa through the Jacobian and accumulate the predicted eef displacement. If the bias-corrected actions accumulate roughly −1 cm of x displacement (eef further in −x, i.e. true x error up by about 1 cm), that confirms the bias causes the 1 cm deficit.

```python
# steady-state gain: windowed mean of dq vs windowed mean of a (5-step windows), approach phase
from numpy.lib.stride_tricks import sliding_window_view as swv
Am=[];Dm=[]
for i in range(100):
    a=tr['actions'][i,5:60,:7]; q=o_tr[i,5:61,14:21]; dq=np.diff(q,axis=0)
    Am.append(swv(a,(8,7))[:,0].mean(1)); Dm.append(swv(dq,(8,7))[:,0].mean(1))
Am=np.concatenate(Am);Dm=np.concatenate(Dm)
# use lag: dq window lags a window by ~2 steps -> crude; fit per joint
g_ss=np.array([np.polyfit(Am[:,j],Dm[:,j],1)[0] for j in range(7)]); print('steady gain dq/a per step', g_ss.round(4))
# counterfactual on target approach
Wo=W
disp=[]
for i in range(20):
    ob=o_tg[i,10:41]; da = policy_act(Wo, corrected(ob))[:, :7]-policy_act(Wo, ob)[:, :7]
    dpos = (J@(da*g_ss).T).T.sum(0)  # accumulated eef displacement difference
    disp.append(dpos)
disp=np.array(disp); print('predicted accumulated eef displacement from removing bias (t=10..40), per ep:\n', disp.round(4))
print('mean', disp.mean(0).round(4))
```