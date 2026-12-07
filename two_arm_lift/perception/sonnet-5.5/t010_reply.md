HYPOTHESIS: the only change in the target environment is a faulty pot-position sensor (+9.8 mm x bias and about 3 mm white noise, applied to pot_pos, both handle positions and both gripper-to-handle vectors). Arm dynamics are unchanged, and the policy's closed-loop reaction to the corrupted handle positions spoils robot0's (and sometimes robot1's) approach and grasp.

The one-step arm response model gives identical coefficients in both environments (k_a about 0.05, k_v about 0.034, R² up to 1.0), so the robots and controllers are unchanged. Now I will check that the recorded target actions are exactly what the original policy outputs on the recorded target observations, i.e. no action noise or extra action corruption. I will also check the gripper and contact physics by comparing finger-closing behaviour (gripper qpos response to a[7]) in both environments. If the actions reproduce exactly, then everything the policy does wrong comes from what it reads, and the fix belongs on the input side.

```python
A_pred_tg = policy_act(W, O_tg.reshape(-1,119)).reshape(20,500,16)
print('target max |pred - recorded| action', np.abs(A_pred_tg - tg['actions']).max())
A_pred_tr = policy_act(W, O_tr.reshape(-1,119)).reshape(100,500,16)
print('train max |pred - recorded|', np.abs(A_pred_tr - tr['actions']).max())
# gripper response: finger qpos change vs gripper action in free (no grasp) steps
def grip_fit(O, A, ph, r):
    gq = slice(65,67) if r==0 else slice(115,117); a = 7 if r==0 else 15
    d = O[:,1:,gq][...,0]-O[:,:-1,gq][...,0]
    m = ~ph[:,:-1,2+r]
    x = A[:,:-1,a][m]; y=d[m]
    return np.round(np.polyfit(x,y,1),5)
for r in [0,1]:
    print('robot',r,'grip fit train', grip_fit(O_tr[seeds], tr['actions'][seeds], tr['phases'][seeds], r), 'target', grip_fit(O_tg, tg['actions'], tg['phases'], r))
```