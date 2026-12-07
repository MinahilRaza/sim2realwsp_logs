HYPOTHESIS: unchanged. The target's failures come from the velocity-gated gripper decisions and the marginally stable delayed feedback, and the fix has to keep enough net drive in the arm.

In ep 9, a7 swings between -4 and +4 as the arm hesitates near the carton (velocity contribution -4.2 to +4.5), and the finger-width term then reads -5 to -6 when the fingers close on nothing. In the open-loop check on the recorded observations, candidate A cuts the a7 sign flips in eps 2 and 16 (37 to 19 and 20 to 15) and leaves 9, 10 and 1 about the same. A remaining question is whether the arm output reduction costs too much net progress. The oscillation in the original cancels itself, so the real forward drive is the slow component. I will compare the 13-step moving average of the arm actions between the original and the candidates on target observations, and also on training observations, as a proxy for net drive per joint. If candidate A keeps at least about 85% of the original net drive, the speed cost is small. If it drops to about 60%, g=0.5 is too aggressive and the 500-step budget could become a problem.

```python
import numpy as np
from scipy.ndimage import uniform_filter1d
def net_drive(Wd,O,win=13,t0=10,t1=300):
    P=policy_act(Wd,O[:, :t1].reshape(-1,64)).reshape(O.shape[0],t1,8)
    ma=uniform_filter1d(P,size=win,axis=1,mode='nearest')[:,t0:t1]
    return np.abs(ma[:,:,:7]).mean(axis=(0,1)), np.abs(ma[:,:,:7]).mean(), P
d0_tg=net_drive(W,O_tg); d0_tr=net_drive(W,O_trall[:20])
print('orig net drive (MA13 |a|) target obs per joint',d0_tg[0].round(2),'mean',round(d0_tg[1],3),'| train obs',d0_tr[0].round(2),'mean',round(d0_tr[1],3))
for c,g in [(1.0,0.5),(1.4,0.6),(1.4,0.5),(1.4,0.4),(1.2,0.5)]:
    Wc_=gain_arm(remap_inputs(*lead_map(c,0.0,None)),g)
    dt_=net_drive(Wc_,O_tg); dr_=net_drive(Wc_,O_trall[:20])
    print(f'c={c} g={g}: net drive ratio target obs {dt_[1]/d0_tg[1]:.2f} (per joint {np.round(dt_[0]/d0_tg[0],2)}) | train obs {dr_[1]/d0_tr[1]:.2f}')
# distribution of the slow component magnitude: how often is the slow drive >0.5 (i.e. the policy is "pushing hard")
ma_orig=uniform_filter1d(d0_tg[2],size=13,axis=1,mode='nearest')[:,10:300,:7]
print('orig: fraction of steps with |slow action|>0.5:',(np.abs(ma_orig)>0.5).mean().round(2),' >0.8:',(np.abs(ma_orig)>0.8).mean().round(2))
```