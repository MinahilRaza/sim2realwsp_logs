HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's close commit is timed by approach cues and essentially ignores the carton-top height, so in the target it often commits 2-4 cm above the short top (gable pinch, knock-over, slip) and succeeds only when its marginal grip decision chatters long enough to probe down to the body.

The model reproduces non-chattering commits well (seeds 1, 3, 4, 24, 39, 40 within a few mm). It fails in the chatter regime, where without carton contact it lets the hand fall through. So the commit decision is marginal and very sensitive, and I can't use the model to tune subtle input remaps. The static sweeps already show the network's grip depends on height only at about −0.04 to −0.07 per cm, against a training commit drive of about +1. No pure input remap can therefore make the policy wait for the correct depth. That leaves an explicit height-aware condition on the close decision. The data supply a physically grounded, environment-independent variable: depth below the carton top, f = eef_z − (2·milk_z − 0.80), using the carton's own resting height. In both environments grasp reliability is a function of f: training ≈85% at f ≈ −0.02 and ≈58% at −0.01; target ≈86% at −0.02 and ≈56% at −0.012. Before building a gate on f, I'll check in all recorded rollouts when a rule "keep the gripper open while f > −0.02" would interfere with the original policy's closed-gripper phases (lift, carry, place, back-off) and how much it would delay training commits.

```python
def fdepth(O): return O[...,51]-(2*O[...,9]-0.80)
for nm,d in [('train',tr),('target',tg)]:
    O_=d['obs']; A_=d['actions']; P_=d['phases']; F=fdepth(O_)
    closed=A_[:,:,7]>0
    for fs in [-0.02,-0.015,-0.01]:
        on=F>fs
        msk_g=P_[:,:,1]; msk_l=P_[:,:,2]; msk_c=P_[:,:,3]; msk_p=P_[:,:,4]
        print(f'{nm} f*={fs}: closed&gate-on frac | grasped {np.mean(on[closed&msk_g]):.3f} lifted {np.mean(on[closed&msk_l]):.3f} carry {np.mean(on[closed&msk_c]):.3f} place {np.mean(on[closed&msk_p]):.3f} not-grasped {np.mean(on[closed&~msk_g&~msk_p]):.3f}')
# f at commit in training / target successes, and f at first grasp
for nm,d,eps in [('train',tr,range(100)),('tg succ',tg,succ),('tg fail',tg,fail)]:
    fc=[fdepth(d['obs'][e,commit_idx(d['actions'][e,:,7])]) for e in eps]
    fg=[fdepth(d['obs'][e,d['phase_first_step'][e,1]]) for e in eps if d['phase_first_step'][e,1]>0]
    print(nm,'f at commit pct10/50/90', np.round(np.percentile(fc,[10,50,90]),4), ' f at first grasp pct10/50/90', np.round(np.percentile(fg,[10,50,90]),4))
```