HYPOTHESIS: The target gripper's command ramp is about 2.6-3.1x slower in both directions. In the original policy the slow finger closing reads as nearly stopped, so the arm's lift latch fires before the fingers reach the carton. That is the main cause; 8 of 10 failures had no two-pad grasp. A recalibration of the finger-velocity input is the justified fix.

Run 75 rules out a joint_acc-based fix for the gripper blips. Replacing joint_acc with its mean does not reduce the closing-phase blips (13.7% → 15.3%). It also delays both the close onset and the release in both environments, so the acceleration input is part of the policy's normal gripper timing, not a separable noise path. The blips stay unaddressed, and Fix A remains the submitted candidate.

One last integrity check concerns the observation clip. The bias-corrected column scaling equals feeding k·qvel to the network only where the normalised finger-velocity inputs are not clipped. I will check clip_obs and the range of the normalised gripper_qvel values in both datasets. If target values stay well inside the clip, A behaves exactly as an input recalibration there. Training values near or beyond clip/k would only limit the (reported, not required) training-environment behaviour.

```python
co=float(NORM['clip_obs']) if 'clip_obs' in NORM else float(clipo)
mu=NORM['obs_mean'] if 'obs_mean' in NORM else mean
sdv=np.sqrt((NORM['obs_var'] if 'obs_var' in NORM else var)+(NORM['epsilon'] if 'epsilon' in NORM else epsn))
for nm,O in [('train',TRO),('target',TGO)]:
    x=(O[...,62:64]-mu[62:64])/sdv[62:64]
    print(nm,'clip_obs',co,'normalised qvel |x| p99 %.2f max %.2f'%(np.percentile(np.abs(x),99),np.abs(x).max()),
          'frac |x|>clip %.4f'%np.mean(np.abs(x)>=co), ' frac |3.05x|>clip %.4f'%np.mean(np.abs(3.05*x)>co))
print('qvel mean',np.round(mu[62:64],5),'sd',np.round(sdv[62:64],4))
print('edits on disk:',edited(), ' best_1 files:',os.listdir('/work/best_1'))
print('best_1 matches current:', all(np.allclose(np.load(f'/work/best_1/{n}.npy'),load(n)) for n in ['W0','b0']))
```