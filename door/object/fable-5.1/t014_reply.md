HYPOTHESIS: the target handle has a restoring spring that the training handle lacks; with the 0.05 rad action scale and kp=50 the arm can only lean on the handle with a limited force, and the policy's actions in the target turning phase are much smaller than in training, so the handle lags, the hand slides off the lever and the handle springs back before the door is open.

The aggregated action statistics show a large difference in the turning phase: in training the policy pushes with near-saturated joint actions (joints 0,1,2,3,5 at +0.5 to +1.0 when the handle is at 0.3-1.3 rad), while in the target the mean joint actions in the same handle-angle ranges are only 0.0-0.4. Since the torque the impedance controller can exert is bounded by kp·0.05·|a| per joint, weaker actions mean a weaker push — exactly what would make a spring-loaded handle lag and the hand slip. I will now compare per-step actions in matched episodes during the turn to see which joints lose their drive in the target and which observation changes (handle lag, eef offset) drive this, using counterfactual forward passes (swap single observation fields between train and target states).

```python
W = current_weights()
e=2
print("ep2: t | train hq a[0:7] | target hq a[0:7]")
for t in range(50,160,10):
    print(t, f"| {o_tr[e,t,13]:.2f}", a_tr[e,t,:7].round(2), f"| {o_tg[e,t,13]:.2f}", a_tg[e,t,:7].round(2))
# verify policy_act reproduces recorded actions
pa = policy_act(W, o_tg[e,50:160]); print("max |policy_act - recorded| (target ep2):", np.abs(pa-a_tg[e,50:160]).max())
```