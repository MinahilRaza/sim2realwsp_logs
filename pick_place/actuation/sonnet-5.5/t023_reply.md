HYPOTHESIS: unchanged. The last block failed with a variable-name clash, not a result. My loop variable `s` (a float from an earlier loop) shadowed the normalisation std array. I will redefine the normalisation constants under unique names, rebuild the scaling helper with them, and rerun the same slow-component test.

```python
import numpy as np
from scipy.ndimage import uniform_filter1d
OBS_MEAN = np.asarray(NORM['obs_mean'], dtype=np.float64)
OBS_STD = np.sqrt(np.asarray(NORM['obs_var'], dtype=np.float64) + float(NORM['epsilon']))
def scaled_dyn_W(sv=1.0, sa=1.0, sg=1.0, W_in=None):
    """Network sees joint_vel*sv, joint_acc*sa, gripper_qvel*sg: columns scaled and bias corrected for the normalisation mean."""
    Wn={k:v.copy() for k,v in (W_in or current_weights()).items()}
    W0=Wn['W0']; b0=Wn['b0']; W0o=W0.copy()
    for cols,f in [(range(35,42),sv),(range(42,49),sa),(range(62,64),sg)]:
        for i in cols:
            W0[:,i]=f*W0o[:,i]; b0 += W0o[:,i]*(f-1.0)*OBS_MEAN[i]/OBS_STD[i]
    return Wn
print('vel mean (should be ~0):', np.round(OBS_MEAN[35:42],4), ' acc mean', np.round(OBS_MEAN[42:49],4), ' gripper qvel mean', np.round(OBS_MEAN[62:64],4))
Otr20=O_trall[:, :250]
P0=policy_act(W,Otr20.reshape(-1,64)).reshape(100,250,8)
def lf(P,w=5): return uniform_filter1d(P,size=w,axis=1,mode='nearest')
L0=lf(P0)
print('slow-component agreement with original on TRAIN obs (steps<250), 5-step MA')
print(' config                       arm mean|dMA|  a7 mean|dMA|  a7 MA sign agree   osc power arm / a7 (win5)')
for nm,(sv,sa,sg) in {'orig':(1,1,1),'v,a x0.7':(.7,.7,1),'v,a x0.5':(.5,.5,1),'v,a x0.3':(.3,.3,1),'v,a x0.5 g x0.5':(.5,.5,.5),'v,a x0.3 g x0.3':(.3,.3,.3),'v,a,g x0':(0,0,0),'a only x0.3':(1,.3,1),'v only x0.3':(.3,1,1)}.items():
    Ws=scaled_dyn_W(sv,sa,sg); P=policy_act(Ws,Otr20.reshape(-1,64)).reshape(100,250,8); L=lf(P)
    print(f' {nm:26s} {np.abs(L[:,:,:7]-L0[:,:,:7]).mean():.3f}         {np.abs(L[:,:,7]-L0[:,:,7]).mean():.3f}        {(np.sign(L[:,:,7])==np.sign(L0[:,:,7])).mean():.3f}              {osc_power(P,5,dims=range(7)):.3f} / {osc_power(P,5,dims=[7]):.3f}')
```