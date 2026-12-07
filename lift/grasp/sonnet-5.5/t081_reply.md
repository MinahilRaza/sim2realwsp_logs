HYPOTHESIS: The target differs only in contact physics (most likely lower finger/cube friction or a heavier cube), so the policy's grasps slip and drop more often, and the policy cannot see this; I still need to pin down which parameter changed.

Run 80 showed that the persistent bad states in the target are the "closed-on-nothing" and tilted-pinch states, while transient ones resolve themselves. Before committing to the gated-override plan, I want direct physical evidence of what changed in contact. I'll compare matched train and target episodes during hold: finger opening, cube height relative to the eef, slip velocity, and how the arm tracks its commands. If the cube sinks relative to the fingers faster in the target, that points to friction. If the arm lags under load, that points to mass. A clear difference would let me design an edit that accounts for it. If nothing differs in hold between matched clean grasps, the failures are just stochastic contact outcomes.

```python
import numpy as np
print([k for k in globals().keys() if k.startswith(('TR_','TG_'))])
F = OBS_FIELDS
print({k:v for k,v in F.items()})
</br>
```

Actually, let me run the comparison directly.

```python
import numpy as np
F = OBS_FIELDS
def sl(n): return F[n]
cz_tr = TR_O[:20,:,2]; cz_tg = TG_O[:,:,2]
ez_tr = TR_O[:20,:,47]; ez_tg = TG_O[:,:,47]
fs_tr = (TR_O[:20,:,56]-TR_O[:20,:,57])*1000; fs_tg = (TG_O[:,:,56]-TG_O[:,:,57])*1000
rel_tr = cz_tr-ez_tr; rel_tg = cz_tg-ez_tg
np.set_printoptions(precision=2, suppress=True, linewidth=200)
for e in range(20):
    # first step where cube lifted > 0.84 in each
    def first(c): 
        i = np.where(c>0.84)[0]; return i[0] if len(i) else -1
    t1, t2 = first(cz_tr[e]), first(cz_tg[e])
    # hold window: 30..60 steps after first lift
    def hold(cz, rel, fs, t):
        if t<0 or t+60>=500: return (np.nan,)*4
        w = slice(t+10,t+60)
        return (rel[w].mean()*100, (rel[t+60]-rel[t+10])*100, fs[w].mean(), cz[w].mean())
    print(e, t1, t2, np.round(hold(cz_tr[e],rel_tr[e],fs_tr[e],t1),2), np.round(hold(cz_tg[e],rel_tg[e],fs_tg[e],t2),2))
```