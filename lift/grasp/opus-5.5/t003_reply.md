HYPOTHESIS: unknown. Actions differ at t=1 while observations are still identical, which suggests the executed action in the target is not the policy's raw output (e.g. a delay, offset, scaling or noise on actions).

Observations differ only at ~1e-7 levels early, yet recorded actions differ from t=1, before any observation difference. So either the recorded "executed" action is transformed from the policy output in the target, or there is numerical nondeterminism. I will recompute the policy's action on the recorded observations in both datasets and compare with the recorded actions. In training they should match exactly; in the target any systematic transformation (lag, gain, bias, per-dimension change) should show up. A clean match in training plus a structured mismatch in the target would confirm an action-side change; matches in both would mean the change is in the dynamics.

```python
W0 = current_weights()
def act_all(O):
    E,T,_ = O.shape
    return policy_act(W0, O.reshape(-1,60)).reshape(E,T,8)
Ptr = act_all(Otr); Ptg = act_all(Otg)
print('train |pred-rec| max', np.abs(Ptr-Atr).max(), 'mean', np.abs(Ptr-Atr).mean())
print('target |pred-rec| max', np.abs(Ptg-Atg).max(), 'mean', np.abs(Ptg-Atg).mean())
print('per dim target mean abs diff', np.abs(Ptg-Atg).mean(axis=(0,1)))
print('per dim train mean abs diff', np.abs(Ptr-Atr).mean(axis=(0,1)))
# check for delay: recorded action at t vs pred at t-1
print('target delay1 diff', np.abs(Ptg[:,:-1]-Atg[:,1:]).mean())
```