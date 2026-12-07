HYPOTHESIS: the target adds a constant +1 cm bias in x and about 3 mm of white noise per axis to the cube_pos and gripper_to_cube_pos observations, and both are corrupting the policy's actions.

The edit is exact by construction (check 1: 4e-8). The matched check against training actions looks less clean, though. At t<5 joint 3 goes from +0.048 to −0.018, and joint 2 gets a +0.028 shift, with a standard error of about 0.005–0.012. That is either an overshoot (the bias is smaller than 1.0 cm) or an effect of the noise. The cube is static in training for t<20, so I can estimate the bias very precisely from the matched pairs over those steps, about 400 samples. I'll also check the noise distribution: mean, std, autocorrelation, and equality of the noise on cube_pos and g2c.

```python
T=20
dcube = O_tg[:,:T,0:3]-O_tr[:20,:T,0:3]           # static phase: bias + noise
dg2c  = O_tg[:,:T,7:10]-O_tr[:20,:T,7:10]
# train cube z settles in first steps -> check train cube static
print('train cube pos std over t<20 (max over eps):', O_tr[:20,:T,0:3].std(1).max(0).round(5))
print('bias estimate cube_pos (mean over eps,t<20):', dcube.mean((0,1)).round(5), ' SE', (dcube.std((0,1))/np.sqrt(20*T)).round(5))
print('  by episode (mean over t) x:', dcube[:,:,0].mean(1).round(4))
print('noise std per axis (after removing per-episode mean):', (dcube-dcube.mean(1,keepdims=True)).std((0,1)).round(5)*np.sqrt(T/(T-1)))
print('g2c diff == cube diff? max abs', np.abs(dg2c - (dcube - (O_tg[:,:T,45:48]-O_tr[:20,:T,45:48]))).max())
# use later static-ish segments? bias from t<=40 only if cube untouched (train cube std small)
res = dcube - dcube.mean(1,keepdims=True)
ac = [np.corrcoef(res[:,:-1,k].ravel(), res[:,1:,k].ravel())[0,1] for k in range(3)]
print('lag-1 autocorr of noise', np.round(ac,3), ' cross-axis corr', np.corrcoef(res.reshape(-1,3).T).round(2).tolist())
from scipy import stats
print('kurtosis (excess) per axis', stats.kurtosis(res.reshape(-1,3),axis=0).round(2))
# predicted vs observed policy shift at t<5, original policy, using ALL 100 train eps with synthetic bias
Wo = {k: load_original(k) for k in NAMES}
for bias in [0.0, 0.005, 0.010]:
    ds=[]
    for s in range(5):
        r_ = np.random.default_rng(s)
        O2 = perturb(O_tr[:,:5], bias, SIG, r_)
        ds.append(policy_act(Wo, O2.reshape(-1,60)).reshape(100,5,8) - a_ref[:,:5])
    d = np.mean(ds,0)
    print(f'synthetic bias {bias} + noise {SIG}, t<5 mean action shift:', d.mean((0,1)).round(3))
```