HYPOTHESIS: the policy acts as a saturating, relay-like controller that includes a velocity, acceleration and finger-motion term. With the target's 3-step effective loop delay (2 steps of command delay plus 1 of observation lag) such a relay feedback must settle into a large limit cycle with a period of about 4 times the delay, which is 12 steps. That matches the observed period. Training, with a delay of about 1 step, gives a period-2 or period-4 chatter that is harmless.

Smoothing only the dynamic channels (vel, acc, finger vel/pos) removes more than half of the oscillation in the target actions: arm 0.344 to 0.146 and a7 0.375 to 0.127. Positional channels carry none of it. To see how much of the action the dynamic channels determine, I will compare the pre-clip outputs with all inputs against the outputs with the dynamic channels set to their mean (neutral), for target episode 3. I will also report how often the sign of the output agrees across all target steps, to see whether the positional drive alone is a stable, consistent command.

```python
import numpy as np
dyn_cols = list(range(35,49))+[62,63]
mu=NORM['obs_mean']
def pre_clip(Wd,O):
    x,pre0,h0,pre1,h1,out=policy_forward(Wd,O.reshape(-1,64)); return out.reshape(O.shape[:-1]+(8,))
def neutralize(O,cols):
    X=O.copy(); X[...,cols]=mu[cols]; return X
for nm,O in [('TARGET',O_tg),('TRAIN20',O_trall[:20])]:
    full=pre_clip(W,O); nodyn=pre_clip(W,neutralize(O,dyn_cols))
    print(nm,'pre-clip output: mean|full|',np.abs(full[:,:200]).mean(axis=(0,1)).round(2))
    print(nm,'                 mean|nodyn|',np.abs(nodyn[:,:200]).mean(axis=(0,1)).round(2))
    print(nm,'   corr(full,nodyn) per dim',np.round([np.corrcoef(full[:,:200,d].ravel(),nodyn[:,:200,d].ravel())[0,1] for d in range(8)],2))
    print(nm,'   sign agreement (clipped) per dim',np.round([(np.sign(np.clip(full[:,:200,d],-1,1))==np.sign(np.clip(nodyn[:,:200,d],-1,1))).mean() for d in range(8)],2))
ep=3
full=pre_clip(W,O_tg[ep:ep+1])[0]; nod=pre_clip(W,neutralize(O_tg[ep:ep+1],dyn_cols))[0]
print('target ep3 joint0 pre-clip full  t30-60:',np.round(full[30:60,0],2)); print('                 nodyn            :',np.round(nod[30:60,0],2))
print('target ep3 a7 pre-clip full  t30-60:',np.round(full[30:60,7],2)); print('               nodyn            :',np.round(nod[30:60,7],2))
```