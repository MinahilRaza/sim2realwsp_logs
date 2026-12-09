HYPOTHESIS: The failure is a limit cycle from the policy's velocity feedback meeting the real arm's extra lag; the leftover static error is goal-dependent and already present in training, so it is a separate, minor issue.

Across 96 diverse goals the standing error averages only about 1.5 cm with no common direction (z mean -0.6 cm, spread 2.4 cm). The 4.5 cm "too high" offset is specific to the four recorded goals, so a global goal offset would not be a principled fix. For the main fault I will now compare fundamentally different input-side edits that leave the resting behaviour unchanged. These are velocity gain reduction, anticipating the delay by extrapolating positions with velocity, low-passing velocity over the history, and averaging the action history, each tested on both surrogates. This shows whether reducing velocity feedback is really the best lever, or whether prediction or filtering does as well while keeping more damping.

```python
def edit_predict(tau, W=None):
    W={k:v.copy() for k,v in (W0orig if W is None else W).items()}
    W0=W['W0']
    for h_ in range(6):
        q_c=cols_of('q',[h_]); qd_c=cols_of('qd',[h_]); e_c=cols_of('err',[h_]); tv_c=cols_of('tipv',[h_])
        W0[:,qd_c]+=tau*W0[:,q_c]
        W0[:,tv_c]+=-5*tau*W0[:,e_c]
    return W
def edit_vel_lowpass(W=None, n=6):
    W={k:v.copy() for k,v in (W0orig if W is None else W).items()}
    W0=W['W0']
    for kind,dim in (('qd',7),('tipv',3)):
        blocks=[cols_of(kind,[h_]) for h_ in range(6)]
        S_=sum(W0[:,b] for b in blocks)
        # network reads the mean velocity of the last n frames instead of each frame
        for h_,b in enumerate(blocks):
            W0[:,b]= S_/n if h_>=6-n else 0.0
    return W
def edit_acthist_mean(gamma, W=None):
    W={k:v.copy() for k,v in (W0orig if W is None else W).items()}
    W0=W['W0']
    blocks=[list(range(150+9*m,159+9*m)) for m in range(10)]
    S_=sum(W0[:,b] for b in blocks)/10
    for b in blocks: W0[:,b]=(1-gamma)*W0[:,b]+gamma*S_
    return W
cands = {'predict 0.03s':edit_predict(0.03),'predict 0.06s':edit_predict(0.06),'predict 0.10s':edit_predict(0.10),
         'vel lowpass 6 frames':edit_vel_lowpass(),'act-hist averaged':edit_acthist_mean(1.0),'predict 0.06 + vel x0.5':edit_vel(0.5,0.5,edit_predict(0.06)),
         'only arm_qd x0':edit_vel(0.0,1.0),'only tip_vel x0':edit_vel(1.0,0.0),'vel x0.1':edit_vel(0.1,0.1)}
for k,W in cands.items():
    ev(W,k)
```