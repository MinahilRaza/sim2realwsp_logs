HYPOTHESIS: the target's pot-position sensor adds a constant +9.8 mm world-x bias plus σ ≈ 2.85 mm white noise to the five pot-derived position fields. The bias makes the policy misplace its hands systematically (robot0's grasp fails), and the input-side calibration (Fix A) removes it exactly, while the noise is benign.

The comparison favours Fix A. On synthetic target observations it cuts the systematic action deviation to 0.0003–0.0005 in every phase, against 0.031–0.040 for the original. The output-side alternative (Fix B, b2 compensation) leaves 0.010–0.0125 of state-dependent residual in the pre-lift phases, because the bias's effect on actions depends on the state. Fix A also degrades gracefully if the bias were 30% off: the residual is about 0.01, still 3–4× better than no fix. As expected, every fix costs in the clean training environment (deviation about 0.03–0.04, mirror image of the target problem); that is reported, not scored. One thing is still missing: evidence that the bias, rather than chance, produces the robot0 failures. I will check whether robot0's no-grasp failures in training cluster in a region of initial pot state (x, y, yaw) that a +1 cm perceived x shift would push more target episodes into. If the target robot0 failures (seeds 5, 7, 11, 12, 37, 43) sit close to that region, it supports the bias as the cause.

```python
init = pd.DataFrame({'seed':range(100),'x':O_tr[:,0,0]*1000,'y':O_tr[:,0,1]*1000,'yaw':np.degrees(yaw(f(O_tr[:,0],'pot_quat')))%360-180,
                     'succ':tr['success'],'g0frac':s_all.g0frac})
print('train robot0 no-grasp seeds:'); print(init.loc[[33,89,95,97,98]].round(1).to_string())
print('target robot0-failure seeds (train twin values):'); print(init.loc[[5,7,11,12,37,43]].round(1).to_string())
print('target successes:'); print(init.loc[[0,1,2,3,4,6,8,9,10,13]].round(1).to_string())
print('train overall: x mean/sd', init.x.mean().round(1), init.x.std().round(1), ' yaw sd', init.yaw.std().round(1))
# logistic-ish look: g0frac vs x and yaw correlation in training
print('corr g0frac with x, y, yaw:', np.round([np.corrcoef(init.g0frac, init[c])[0,1] for c in ['x','y','yaw']],2))
```