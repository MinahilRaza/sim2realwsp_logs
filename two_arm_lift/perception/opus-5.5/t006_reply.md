HYPOTHESIS: The pot-position observation in the target has a constant +1 cm x bias plus about 3 mm of white noise per axis. That it is sensor error and not a physically moved pot is still to be confirmed. It misleads the arms' reach and grasp and makes holding noisier.

The held-phase comparison does not discriminate. The policy servos gripper_to_handle towards its own set point, so a sensor bias would be absorbed by grasping the bar 1 cm further along, and the observed vector would look the same. The noise is visible, though: pot-minus-gripper-midpoint jitter while held rises from 2.4/4.1/1.2 mm to 3.6/6.3/3.3 mm. The recorded rewards are a better test, because they are computed from the true distances d_i = |handle - grip site|. I will first check that I can reproduce the training rewards exactly from the next observation. Then, in the target, I will compare the reward predicted from the raw observations with the one predicted after subtracting the (0.01, 0, 0) bias. If the bias-corrected prediction fits the target rewards much better (residual near the noise floor), the pot is in its training place and only the sensor is off.

```python
def reward_from_obs(o_next, ph, bias=np.zeros(3)):
    g0 = o_next[:,13:16]-bias; g1 = o_next[:,16:19]-bias
    d0 = np.linalg.norm(g0,axis=1); d1=np.linalg.norm(g1,axis=1)
    r = 0.1*(1-np.tanh(10*d0)) + 0.1*(1-np.tanh(10*d1)) + 0.15*ph[:,2] + 0.15*ph[:,3]
    q = o_next[:,3:7]  # x,y,z,w
    # up axis z-component: 1 - 2(x^2+y^2)
    cz = 1-2*(q[:,0]**2+q[:,1]**2); tilt = np.degrees(np.arccos(np.clip(cz,-1,1)))
    e = o_next[:,2]-bias[2] - 0.87
    both = ph[:,2]&ph[:,3]
    r = r + both*0.4*np.clip(e/0.10,0,1)*np.maximum(0,1-tilt/30)
    succ = ph[:,5] & (tilt<30)
    return np.where(succ, 1.0, r)
def fit_err(D, e, bias):
    o = D['obs'][e]; ph = D['phases'][e]; r = D['rewards'][e]
    rp = reward_from_obs(o[1:], ph[:-1], bias)
    m = ~ph[:-1,5]  # exclude success steps
    return np.abs(rp-r[:-1])[m]
err_tr = np.concatenate([fit_err(tr,e,np.zeros(3)) for e in range(100)])
print('train reward reproduction: mean abs err', err_tr.mean(), 'max', err_tr.max())
for b in [np.zeros(3), np.array([0.01,0,0]), np.array([-0.01,0,0]), np.array([0.005,0,0])]:
    err = np.concatenate([fit_err(tg,e,b) for e in range(20)])
    # restrict to pre-grasp phase where distance terms dominate
    print('target bias', b, 'mean abs err', err.mean().round(5), 'median', np.median(err).round(5))
```