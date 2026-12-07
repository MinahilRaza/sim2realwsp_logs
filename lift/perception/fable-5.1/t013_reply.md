HYPOTHESIS: the target environment corrupts only the cube-position sensor (+1.00 cm x-bias, 3 mm white noise); the bias shifts the policy's grasp in −x of its learned set point into the region (true hold offset < −2 cm) where grasps become edge/diagonal and slip, while the noise adds zero-mean command jitter that the slow joint controller largely filters.

The training data give a clear physical picture of grasp quality: all five narrow (edge/diagonal) grasps have hold x-offset below −2.3 cm, and the (−4, −2] cm bin has 62% success vs 88–100% in every other bin; in the target, the two early drops (0, 10) have true offsets of −2.8 cm. The target true offsets are shifted by about −0.7 cm relative to the matched training episodes (partial transfer of the 1 cm bias through the closed loop), confirming that the perceived shift moves the grasp. I will now measure the paired transfer ratio precisely, look at the finger-width-vs-offset relation on both sides of zero (to see whether the safe window is symmetric), and quantify how often the 3 mm noise alone flips the sign of the gripper command near the grasp, to decide whether candidate 1 (exact de-biasing) should be complemented by a small set-point shift or a noise-related change.

```python
# paired transfer ratio: target true hold offset - training hold offset (matched eps, exclude bad grasps? use all)
tr20 = df.iloc[:20]
paired = dft['gx_true'].values - tr20['gx'].values
print('paired diff target_true - train hold x offset: mean %.4f  median %.4f  std %.4f' % (paired.mean(), np.median(paired), paired.std()))
print('per-episode:', paired.round(4))
# finger width vs offset, all 100 train eps, finer bins incl positive side
df['gxbin2']=pd.cut(df.gx,[-0.03,-0.025,-0.02,-0.015,-0.01,-0.005,0,0.005,0.01,0.015])
print(df.groupby('gxbin2',observed=True).agg(n=('ep','size'), succ=('succ','mean'), finger_mean=('finger','mean'), finger_min=('finger','min'), nlift=('nlift','mean')).round(4))
# noise effect on gripper sign near grasp (train obs with synthetic noise, 5 seeds)
flips=[]; 
for s in range(5):
    rng=np.random.default_rng(s); n=rng.normal(0,0.0029,size=obs_tr.shape[:2]+(3,))
    On=obs_tr.copy(); On[...,0:3]+=n; On[...,7:10]+=n
    An=act(W,On); Ac=act(W,obs_tr)
    for ph,sl in {'reach':slice(0,80),'grasp':slice(80,120),'hold':slice(150,450)}.items():
        flips.append((s,ph,np.mean(np.sign(An[:,sl,7])!=np.sign(Ac[:,sl,7])), np.abs(An[:,sl,7]-Ac[:,sl,7]).mean()))
fl=pd.DataFrame(flips,columns=['seed','phase','frac_sign_flip_a7','mean_abs_da7']); print(fl.groupby('phase').mean(numeric_only=True).round(4))
```