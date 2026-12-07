HYPOTHESIS: The target's pot-position sensor reports the pot +1.0 cm off in world x (rest-phase estimate 0.0098 ± 0.0002 m; the reward fit gives 0.009-0.010) and adds white, axis-independent Gaussian noise of σ ≈ 2.9 mm per step. Only the 15 pot-derived inputs are affected, and the policy's reach, grasp and holding are thrown off by both the offset and the jitter.

Run 7 confirms the corruption is confined to the pot-derived fields. Joint cos/sin, the gripper_to_handle = handle - eef identities and the joint velocities are all as internally consistent as in training. The noise is white (lag-1 autocorrelation about -0.05) and uncorrelated across axes. Now I need to know which of the two corruptions causes the failures and through which network pathway. I will run counterfactual forward passes on the 100 training rollouts. I will add (a) only the +1 cm x bias, (b) only common-mode 2.9 mm noise, and (c) both, to the 15 pot-derived input columns, and measure how much each action dimension changes relative to its normal spread. I will also list the normalisation std of those inputs, which tells how loud a 1 cm or 3 mm error is to the network. Whichever perturbation moves the arm and gripper actions most is the likely failure driver.

```python
mu = NORM['obs_mean']; sd = np.sqrt(NORM['obs_var']+NORM['epsilon'])
pot_cols = {'pot_pos':[0,1,2],'handle0':[7,8,9],'handle1':[10,11,12],'g0h0':[13,14,15],'g1h1':[16,17,18]}
for k,c in pot_cols.items(): print(k, 'sd', sd[c].round(4), 'mean', mu[c].round(4))
print('clip_obs', NORM['clip_obs'])
POSC = np.array([0,1,2,7,8,9,10,11,12,13,14,15,16,17,18])
def perturb(obs, bias=np.zeros(3), noise_sd=0.0, rng=None):
    o = obs.copy()
    n = np.zeros(o.shape[:-1]+(3,))
    if noise_sd>0: n = rng.normal(0, noise_sd, n.shape)
    v = bias + n
    for c0 in [0,7,10,13,16]: o[..., c0:c0+3] += v
    return o
rng = np.random.default_rng(0)
O = tr['obs'].reshape(-1,119); A0 = policy_act(W, O)
a_sd = A0.std(0)
for nm,(b,ns) in {'bias':(np.array([0.01,0,0]),0), 'noise':(np.zeros(3),0.0029), 'both':(np.array([0.01,0,0]),0.0029)}.items():
    A1 = policy_act(W, perturb(O,b,ns,rng))
    dA = A1-A0
    print(nm, 'mean dA', np.round(dA.mean(0),3))
    print(nm, ' rms dA', np.round(np.sqrt((dA**2).mean(0)),3))
print('action sd train', np.round(a_sd,3))
```