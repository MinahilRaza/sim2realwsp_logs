HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency. While the force-limited handle turns slowly, the free hand orientation runs ahead of it, and the policy, reading turning progress from hand orientation (direction Dq), switches to its pull phase before the latch.

The velocity/acceleration halving add-on is rejected. Its turn-phase shift lands on the free joints, which would grow the posture lead behind the failures:

- a0 rises by 0.11–0.21 and a5 by 0.07–0.18, while a4 falls by 0.15–0.32.
- The gripper command a7 rises by 0.13–0.39.
- Push along the lever barely changes (0.490 to 0.501), while the sliding component grows.

Its stability benefit addresses a symptom that does not separate successes from failures in the data. So the candidate stays R1.0 alone, the orientation-reading edit.

Next I run the broad robustness checks on all recorded situations (100 training and 20 target episodes):

- **Per-episode action change.** Mean and maximum smoothed |Δa| per phase, to catch any episode where the edit changes behaviour unexpectedly.
- **Timing of the a1 drop.** When a1 first drops below 0.5 (smoothed), original vs edited. It should be unchanged in training and target successes and later in target failures.
- **Dependence on particular episodes.** I rebuild the edit's two data-derived pieces from disjoint halves: the Dq direction from failures {2, 4, 5, 11} vs {12, 13, 14, 15}, and the door-state model from training episodes 0–49 vs 50–99. If directions agree closely (cosine above about 0.9) and the rebuilt edits reproduce the onset a1 recovery, the fix does not rely on a few episodes.

```python
def smooth(x, k=8): return np.apply_along_axis(lambda v: np.convolve(v, np.ones(k)/k, mode='same'), 0, x)
def a1_drop_time(Wd, O, e):
    a = smooth(policy_act(Wd, O[e])[:,1]); hq = O[e,:,13]
    c = np.where((a<0.5)&(hq>0.5))[0]; return int(c[0]) if len(c) else -1
rows=[]
for env,O,n in [('tr',O_tr,100),('tg',O_tg,20)]:
    for e in range(n):
        a0 = policy_act(Wo, O[e]); a1 = policy_act(Wbest, O[e]); da = np.abs(smooth(a1-a0))
        hq=O[e,:,13]; hg=O[e,:,6]
        ph = {'reach':hq<0.02, 'turn':(hq>0.05)&(hg<0.05), 'pull':hg>=0.05}
        rows.append(dict(env=env, ep=e, S=int((S_tr if env=='tr' else S_tg)[e]), maxda=da[:,:7].max().round(2),
                         **{f'{k}_mda': (np.abs(a1-a0)[m][:, :7].mean().round(3) if m.any() else np.nan) for k,m in ph.items()},
                         t_drop_o=a1_drop_time(Wo,O,e), t_drop_e=a1_drop_time(Wbest,O,e)))
R = pd.DataFrame(rows)
for env in ['tr','tg']:
    r = R[R.env==env]
    print(env, 'phase mean|da| (avg over eps): reach %.3f turn %.3f pull %.3f' % (r.reach_mda.mean(), r.turn_mda.mean(), r.pull_mda.mean()),
          '| max smoothed |da| p50/p90/max: %.2f/%.2f/%.2f' % tuple(np.percentile(r.maxda,[50,90,100])))
rt = R[R.env=='tr']; same = (rt.t_drop_o==rt.t_drop_e).mean(); dd = (rt.t_drop_e-rt.t_drop_o)[(rt.t_drop_o>0)&(rt.t_drop_e>0)]
print('train: a1-drop time identical in %.0f%% eps; shift mean %.1f, max |shift| %d' % (100*same, dd.mean(), np.abs(dd).max()))
print('train eps with largest max|da|:', rt.sort_values('maxda').tail(4)[['ep','S','maxda','turn_mda','pull_mda']].to_dict('records'))
print(R[R.env=='tg'][['ep','S','maxda','turn_mda','t_drop_o','t_drop_e']].to_string(index=False))
# split-half reconstruction
def build_from(fail_subset, tr_subset):
    S_=[]; R_=[]
    for e in fail_subset:
        t_on=ons[e]; o=O_tg[e,t_on-4:t_on+5]; tref=int(np.argmin(np.abs(O_tr[e,:200,13]-o[:,13].mean()))); ref=O_tr[e,tref]
        r=o.copy(); r[:,14:35]=ref[14:35]; r[:,52:60]=ref[52:60]; S_.append(o); R_.append(r)
    S_=np.concatenate(S_); R_=np.concatenate(R_)
    Dn=((S_[:,qi]-R_[:,qi]).mean(0))/sig[qi]; Du=Dn/np.linalg.norm(Dn)
    Pp=((O_tr[tr_subset][..., qi]-NORM['obs_mean'][qi])/sig[qi])@Du
    X=np.c_[np.ones(Pp.size), O_tr[tr_subset][:,:,13].ravel(), O_tr[tr_subset][:,:,6].ravel()]; c_,*_=np.linalg.lstsq(X,Pp.ravel(),rcond=None)
    return Du, c_
for fs, ts, lab in [([2,4,5,11], list(range(0,50)), 'A'), ([12,13,14,15], list(range(50,100)), 'B')]:
    Du, c_ = build_from(fs, ts)
    Wd = {k: v.copy() for k, v in Wo.items()}; s = Wd['W0'][:, qi]@Du; mu=NORM['obs_mean']
    Wd['W0'][:, qi] -= np.outer(s, Du); Wd['W0'][:,13] += s*c_[1]*sig[13]; Wd['W0'][:,6] += s*c_[2]*sig[6]; Wd['b0'] = Wd['b0'] + s*(c_[0]+c_[1]*mu[13]+c_[2]*mu[6])
    print(f'half {lab}: cos(Du, Dq_u) {Du@Dq_u:.3f}, coef {np.round(c_,2)}, a1 onset (all fails) {policy_act(Wd,OnS)[:,1].mean():.2f}, tol@+.4/+.8 {np.round([policy_act(Wd, S_l_tg + L*dl1[None])[:,1].mean() for L in [0.4,0.8]],2)}, |a - a_R1.0| on train turn {np.abs(policy_act(Wd,Stn)-policy_act(Wbest,Stn)).mean():.3f}')
```