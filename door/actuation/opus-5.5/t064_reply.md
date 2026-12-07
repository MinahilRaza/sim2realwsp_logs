HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency. At the lever, the contact-constrained hand position advances only with the force-limited handle, while the free hand pitch advances at the servo's free speed. The hand orientation runs ahead of the handle, and the policy, which reads its turning progress largely from hand orientation along one direction, switches to its pull phase before the latch.

The orientation-lead direction (Dq) is a clean, one-dimensional progress cue.

- **Stable in reach.** In training it sits at −1.85 ± 0.32 during reach, with only 0.11 spread across episodes just before contact.
- **Tracks the handle in turn.** During the turn it rises with handle angle (−1.99 + 3.29·hq, R² 0.63), and it reaches +2.74 in pull.
- **Separates outcomes.** Relative to that training relation, target failures lead by +0.79 to +1.52 (mean 1.18), target successes by −0.26 to +0.71 (mean 0.25).
- **Carries the misread.** Removing only this one component at the failure onsets raises a1 from 0.57 to 0.83, the same as swapping the whole orientation back.

So the edit candidate is: make the network read this one orientation coordinate as the value implied by the door state (handle and hinge angles), where training shows they agree, instead of from the hand.

To set this up I first fit the data model linking this coordinate to door state, coordinate = c0 + c1·hq + c2·hinge, on all training phases. I then measure how much the policy's actions actually depend on this coordinate in each phase, to see whether it also serves as orientation feedback. Next, I build the edit for blend weights α = 0.5 and α = 1 (the fraction of the reading moved from the hand to the door state). The offline checks I am stating in advance are:

1. At failing-episode onsets and stalls, a1 should rise toward its pushing value.
2. In training reach, turn and pull, actions should barely change (mean |Δa| small).
3. Target successes should be largely unchanged.

```python
# data model: Dq-coordinate vs door state (train, all phases incl. reach)
Ptr = P; Mall = np.ones_like(hqT, bool)
Xd = np.c_[np.ones(Mall.sum()), hqT[Mall], hgT[Mall]]; Yd = Ptr[Mall]
cd, *_ = np.linalg.lstsq(Xd, Yd, rcond=None)
for lab, m in [('reach',mR),('turn',mT),('pull',mP)]:
    pr = np.c_[np.ones(m.sum()), hqT[m], hgT[m]]@cd; y = Ptr[m]
    print(f'{lab:5s} resid mean {np.mean(y-pr):+.2f} sd {np.std(y-pr):.2f} (raw sd {y.std():.2f})')
print('coef c0,c_hq,c_hinge', np.round(cd,3))
# policy sensitivity to the Dq coordinate (directional derivative of actions) by phase
def dproj(Wd, S, eps=0.2):
    sp = S.copy(); sm = S.copy(); sp[:, qi] += eps*Dq_u*sig[qi]; sm[:, qi] -= eps*Dq_u*sig[qi]
    return (np.clip(raw_act(Wd, sp),-1,1) - np.clip(raw_act(Wd, sm),-1,1))/(2*eps)
Sr = Oall[(Oall[:,13]<0.02)][::7]; Stn = Oall[(Oall[:,13]>0.05)&(Oall[:,13]<1.13)&(Oall[:,6]<0.05)][::3]; Sp = Oall[Oall[:,6]>0.1][::7]
for lab,S in [('reach',Sr),('turn',Stn),('pull',Sp)]:
    print(f'd a / d Dq-coord, {lab:5s} median', np.round(np.median(dproj(Wo,S),0),2))
s_unit = Wo['W0'][:, qi] @ Dq_u
def make_R(alpha, Wbase=None):
    Wd = {k: v.copy() for k, v in (Wbase or Wo).items()}
    s = Wd['W0'][:, qi] @ Dq_u
    Wd['W0'][:, qi] -= alpha * np.outer(s, Dq_u)
    mu = NORM['obs_mean']
    Wd['W0'][:, 13] += alpha * s * cd[1] * sig[13]
    Wd['W0'][:, 6]  += alpha * s * cd[2] * sig[6]
    Wd['b0'] = Wd['b0'] + alpha * s * (cd[0] + cd[1]*mu[13] + cd[2]*mu[6] - 0.0)
    return Wd
# note: projection p = Dq_u . x_quat with x = (obs-mu)/sig, so removing alpha*s*p and adding alpha*s*f(door) is exact in pre-activation
RS = {'R0.5': make_R(0.5), 'R1.0': make_R(1.0)}
StallS = np.concatenate([O_tg[e, 400:500] for e in fails])
TgSucc = np.concatenate([O_tg[e] for e in succ])
for name, Wd in RS.items():
    print(f'== {name}: a1 onset {policy_act(Wd,OnS)[:,1].mean():.2f} (orig {policy_act(Wo,OnS)[:,1].mean():.2f}); stall a {np.round(policy_act(Wd,StallS).mean(0),2)}')
    for lab, S in [('train reach',Sr),('train turn',Stn),('train pull',Sp),('tg succ all',TgSucc[::3])]:
        da = np.abs(policy_act(Wd,S)-policy_act(Wo,S)).mean(0)
        print(f'   {lab:12s} mean|da| {np.round(da,3)}')
print('orig stall a', np.round(policy_act(Wo,StallS).mean(0),2))
```