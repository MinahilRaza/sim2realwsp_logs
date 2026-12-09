HYPOTHESIS: The failure comes from the slower, 10 Hz-sampled real arm response (about 3 steps of dead time plus roughly 0.15 s following time) destabilising the policy's own correction loop at about 4 Hz; observations themselves are consistent.

The state is fresh (no repeated rows) and reported joint velocities match differentiated positions in timing and scale to within 3-4%, so the observations are not delayed or mis-scaled. The sent command predicts joint motion best with about 3 steps of delay and a 0.14-per-step following gain, far slower than training where joints trail the reference by 1-2 steps. Next I will localise the oscillation inside the policy: on late target observations I let only one input group keep its oscillation (all others smoothed over one period) and measure how much action ripple each group alone produces, and in which phase. This shows which input pathway to edit.

```python
from numpy.lib.stride_tricks import sliding_window_view
Wd = {n: load_original(n).astype(np.float64) for n in NAMES}
def act(W, X):
    out = policy_act(W, X)
    return np.asarray(out)
test = tg['obs'][1,:tg['length'][1]]
print(np.abs(act(Wd,test)[:, :] .clip(-3,3)- tg['actions'][1,:len(test)]).max())
def smooth(x, w=11):
    pad = w//2
    xp = np.pad(x, ((pad,pad),(0,0)), mode='edge')
    return sliding_window_view(xp, w, axis=0).mean(-1)
cols = {k:[] for k in ['q','err','qd','tipv','tgt','base','act']}
cols['base'] = list(range(0,12))
for h in range(6):
    o = 12+23*h
    cols['q'] += list(range(o,o+7)); cols['qd'] += list(range(o+7,o+14)); cols['tgt'] += list(range(o+14,o+17))
    cols['err'] += list(range(o+17,o+20)); cols['tipv'] += list(range(o+20,o+23))
cols['act'] = list(range(150,240))
def late_segments(D, idx, k=120):
    return [D['obs'][i, D['length'][i]-k:D['length'][i]].astype(np.float64) for i in idx if D['length'][i]>=k+100]
segs = late_segments(tg, range(20))
def hp_rms(a, trim=8):
    return np.sqrt(np.mean((a - smooth(a))[trim:-trim]**2, axis=0))
res = {}
base_full = []; 
for g in ['FULL','q','err','qd','tipv','act','base','q+err','qd+tipv','q+err+qd+tipv']:
    sq = []
    for x in segs:
        xs = smooth(x)
        if g=='FULL': xm = x
        else:
            xm = xs.copy()
            for part in g.split('+'):
                xm[:,cols[part]] = x[:,cols[part]]
        a = act(Wd, xm)
        sq.append(hp_rms(a)**2)
    res[g] = np.sqrt(np.mean(sq,axis=0))
    print(f"{g:16s}", np.round(res[g],3))
```