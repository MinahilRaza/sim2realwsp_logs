HYPOTHESIS: the target arm controller has a 2-step (100 ms) command dead time and roughly half the stiffness (critically damped, ω≈5 rad/s vs ≈7 in training), so the arm moves ~25–50% slower and lags the policy's commands; the policy's learned arm–gripper coordination (closing the fingers while descending at the training speed) then fails — fingers close before the hand is low enough and push the carton over — and its bang-bang fine positioning turns into slow limit cycles.

The pulse-response simulation shows the target joint displacement per unit action is 0.0040–0.0055 rad vs 0.0057–0.0076 in training (≈72%), delayed by 2 steps and with a slower rise; the first-step velocity (0.048 rad/s), first-step displacement (0.0013 rad) and steady-state velocity (0.118 rad/s) are all reproduced by a critically damped controller with ω≈5 rad/s (kp≈25) — one parameter fits three numbers — preceded by a 2-step dead time. Action sign-flip rates drop from 0.7 to 0.2 per step (chattering becomes slow limit cycles), and joint wobble doubles. Next I will compute finite-difference sensitivities of each policy output to each normalised observation field (averaged over many recorded states) to find which inputs drive the gripper command and the joint commands; this decides where a lead/gain compensation edit should act.

```python
W = current_weights()
rng = np.random.default_rng(0)
# sample states from training rollouts
idx_e = rng.integers(0,100,3000); idx_t = rng.integers(0,500,3000)
S = tr['obs'][idx_e, idx_t]
x, pre0, h0, pre1, h1, out = policy_forward(W, S)
print('out shape', out.shape, 'frac saturated |out|>1 per action', np.round((np.abs(out)>1).mean(0),2))
# finite-difference jacobian wrt normalised input: perturb x directly
def fwd_from_x(W, x):
    h0 = np.tanh(x@W['W0'].T + W['b0']); h1 = np.tanh(h0@W['W1'].T + W['b1']); return h1@W['W2'].T + W['b2']
base = fwd_from_x(W, x)
J = np.zeros((8,64))
eps=1e-3
for i in range(64):
    xp = x.copy(); xp[:,i]+=eps
    J[:,i] = np.abs((fwd_from_x(W,xp)-base)/eps).mean(0)
# aggregate per field
rows=[]
for n,s in OBS_FIELDS.items():
    rows.append([n]+list(np.round(J[:,s].sum(1),2)))
df = pd.DataFrame(rows, columns=['field']+[f'a{j}' for j in range(8)]).set_index('field')
print(df)
print('W0 col norms by field:', {n: round(float(np.linalg.norm(W['W0'][:,s])),2) for n,s in OBS_FIELDS.items()})
```