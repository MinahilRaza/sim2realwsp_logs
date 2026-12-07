HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency. While the force-limited handle turns slowly, the free hand orientation and elbow posture run ahead of it. The policy reads its turning progress partly from that posture (orientation coordinate Dq and joint configuration), so it switches to its pull phase before the latch.

The reading edit works as intended offline. It makes the network read the Dq orientation coordinate as the value implied by the door state, using a data model fitted on training (coordinate = −1.64 + 2.3·hq + 2.3·hinge; reach residual sd 0.25).

| Check | Original | Blend α = 1 |
|---|---|---|
| a1 at the 8 failure onsets | 0.57 | 0.92 |
| a1 at stall states | −0.20 | +0.55 |
| Largest mean action change, training reach / turn / pull | — | ≤0.03 / ≤0.03 / ≤0.05 |
| Largest mean action change, target successes | — | ≤0.04 |

The policy's direct sensitivity to this coordinate is small for every action except a4 (about 0.12). So the coordinate acts as a phase cue, not as an orientation-feedback channel, and the re-reading removes little control.

The stall-state a1 of only 0.55 shows the joint-position inputs still carry part of the misread. Next I build the analogous joint-space lead coordinate: the onset-minus-restored direction in the joint position/cos/sin inputs. I check whether it is predictable from door state in training without large reach variation. I then test the joint-only and combined (orientation + joint) versions with the same offline checks. A combined edit is worth keeping only if it raises onset and stall a1 further while keeping training-phase action changes about as small.

```python
ji = list(range(14,35))
xo = normalize(OnS); xr = normalize(OnR)
Dj_n = (xo[:, ji] - xr[:, ji]).mean(0); Dj_u = Dj_n/np.linalg.norm(Dj_n)
print('joint-input lead |norm-space|', np.linalg.norm(Dj_n).round(2), ' q part (raw rad):', np.round((OnS[:,14:21]-OnR[:,14:21]).mean(0),2))
def projJ(O): return ((O[..., ji] - NORM['obs_mean'][ji]) / sig[ji]) @ Dj_u
PJ = projJ(O_tr)
for lab, m in [('reach',mR),('turn',mT),('pull',mP)]:
    print(f'train {lab:5s}: projJ mean {PJ[m].mean():+.2f} sd {PJ[m].std():.2f}')
lateJ = [PJ[e, max(first(O_tr[e,:,13]>0.02)-5,0)] for e in trS]
print('projJ just before contact: sd across eps', np.std(lateJ).round(2))
cj, *_ = np.linalg.lstsq(Xd, PJ[Mall], rcond=None)
for lab, m in [('reach',mR),('turn',mT),('pull',mP)]:
    pr = np.c_[np.ones(m.sum()), hqT[m], hgT[m]]@cj; y = PJ[m]
    print(f'{lab:5s} resid mean {np.mean(y-pr):+.2f} sd {np.std(y-pr):.2f}')
print('coef', np.round(cj,3))
for lab,O,eps in [('tg succ',O_tg,succ),('tg fail',O_tg,fails)]:
    Pt = projJ(O); res=[]
    for e in eps:
        m = (O[e,:,13]>0.5)&(O[e,:,13]<1.13)&(np.arange(500)<(ons.get(e,500)))
        res.append((Pt[e,m] - np.c_[np.ones(m.sum()), O[e,m,13], O[e,m,6]]@cj).mean())
    print(f'{lab}: turn residual (joint lead) mean {np.mean(res):+.2f}  per ep {np.round(res,2)}')
def make_RJ(alpha, idx, Du, coef, Wbase=None):
    Wd = {k: v.copy() for k, v in (Wbase or Wo).items()}
    s = Wd['W0'][:, idx] @ Du; mu = NORM['obs_mean']
    Wd['W0'][:, idx] -= alpha*np.outer(s, Du)
    Wd['W0'][:, 13] += alpha*s*coef[1]*sig[13]; Wd['W0'][:, 6] += alpha*s*coef[2]*sig[6]
    Wd['b0'] = Wd['b0'] + alpha*s*(coef[0] + coef[1]*mu[13] + coef[2]*mu[6])
    return Wd
RS['RJ1.0'] = make_RJ(1.0, ji, Dj_u, cj)
RS['RQ1+RJ1'] = make_RJ(1.0, ji, Dj_u, cj, Wbase=make_R(1.0))
RS['RQ1+RJ.5'] = make_RJ(0.5, ji, Dj_u, cj, Wbase=make_R(1.0))
for name in ['R1.0','RJ1.0','RQ1+RJ.5','RQ1+RJ1']:
    Wd = RS[name]
    print(f'== {name}: a1 onset {policy_act(Wd,OnS)[:,1].mean():.2f}; stall a {np.round(policy_act(Wd,StallS).mean(0),2)}')
    for lab, S in [('train reach',Sr),('train turn',Stn),('train pull',Sp),('tg succ all',TgSucc[::3])]:
        da = np.abs(policy_act(Wd,S)-policy_act(Wo,S)).mean(0)
        print(f'   {lab:12s} mean|da| {np.round(da,3)}')
```