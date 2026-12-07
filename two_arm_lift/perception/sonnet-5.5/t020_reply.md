HYPOTHESIS: the target's pot-position sensor has a constant world-x bias of about +1 cm (plus about 3 mm white noise), common to pot_pos, handle0/1_xpos and gripper0/1_to_handle0/1. The policy servos each hand toward the biased handle position, ending about 1 cm off in +x (robot0's eef is already +4 to +6 mm in x by step 15), which degrades robot0's grasp. The noise contributes about 10 times less systematic change.

The actual eef divergence at step 15 is mostly in world +x (3.4 to 6 mm), as expected if the hand follows the biased handle estimate. The joints move only about 1/7 of the summed command because the impedance controller lags, consistent with the fitted Δq ≈ 0.0025·a + 0.034·q̇. The natural, cause-level fix is to cancel the sensor bias inside the first layer: b0 ← b0 − W0[:, cols]·(b/σ_cols) on the five x-columns. That makes the network see exactly what it would see without the bias. Before saving it I will pin down the bias precisely. I will use all 20 episodes over steps 0 to 14 against the twin's pot position at the same step (the pot is static before contact), check that y and z have zero bias, and check that the noise is Gaussian with the same σ on each axis.

```python
C = (f(O_tg[:,:15],'pot_pos') - f(O_tr[seeds][:, :15],'pot_pos')).reshape(-1,3)
print('n', len(C), 'bias mm', np.round(C.mean(0)*1000,2), 'SE mm', np.round(C.std(0)/np.sqrt(len(C))*1000,2), 'noise sd mm', np.round(C.std(0)*1000,2))
from scipy import stats
for ax in range(3):
    z = (C[:,ax]-C[:,ax].mean())
    print('axis',ax,'kurtosis',round(stats.kurtosis(z),2),'skew',round(stats.skew(z),2), 'shapiro p', round(stats.shapiro(z).pvalue,3))
print('corr between axes', np.round(np.corrcoef(C.T),2))
# temporal autocorrelation of noise at lag1
N = (f(O_tg[:,:15],'pot_pos') - f(O_tr[seeds][:, :15],'pot_pos'))
N = N - N.mean((0,1))
print('lag1 autocorr', np.round([np.corrcoef(N[:,1:,a].ravel(), N[:,:-1,a].ravel())[0,1] for a in range(3)],2))
```