HYPOTHESIS: the target's pot-position sensor adds a constant +9.8 mm world-x bias and about 3 mm white noise, common to the five pot and handle position fields (handle − pot is noise-free, and g2h = handle − eef holds exactly). The bias, by shifting where the policy believes the handle is, is the main reason robot0 does not commit to a grasp. The noise is a secondary perturbation.

The structure of the corruption is confirmed. The policy's per-step sensitivity is moderate (at most about 0.026 action units per mm, robot1's joint 3 to y; robot0's gripper about 0.005 to 0.008 per mm). A 10 mm bias therefore shifts some actions by up to 0.1 to 0.15 at every step, and in closed loop that integrates into a different hand position. To separate bias from noise causally on the recorded failure states, I will build counterfactual target observations. These are (i) debiased, by subtracting the 9.8 mm x bias, (ii) denoised, with the five fields replaced by a centred moving average over time (the true pot moves smoothly, the noise is white), and (iii) both. I will then compare robot0's gripper command a7 and arm actions with the recorded ones during the critical approach window of the failed episodes. If debiasing turns a7 positive (close) where the training twin closed, the bias is confirmed as the trigger.

```python
from scipy.ndimage import uniform_filter1d
def denoise(Oep, size=9):
    O = Oep.copy()
    sm = uniform_filter1d(f(Oep,'pot_pos'), size=size, axis=0, mode='nearest')
    n_est = f(Oep,'pot_pos') - sm
    for nm in POSF: O[:, P[nm]] -= n_est
    return O
def cf_actions(k):
    Oep = O_tg[k]
    variants = {'raw':Oep, 'debias':corrupt(Oep,-bias_vec), 'denoise':denoise(Oep), 'both':corrupt(denoise(Oep),-bias_vec)}
    return {v:policy_act(W,o) for v,o in variants.items()}
for k in [18,19,5,7]:
    s=seeds[k]; cf=cf_actions(k)
    print(f'seed {s}: a7 averaged over windows (train twin first)')
    for w0 in [15,25,35,45,60,80]:
        w=slice(w0,w0+10)
        print('  steps',w0, 'train',round(float(tr['actions'][s,w,7].mean()),2), ' '.join(f'{v}:{cf[v][w,7].mean():.2f}' for v in cf))
```