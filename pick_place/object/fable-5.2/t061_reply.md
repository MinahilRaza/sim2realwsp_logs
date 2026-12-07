HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's approach is a ballistic forward-and-down glide whose close is timed for the tall carton, so on the short carton the first close lands at the top edge and pinches or tips it unless it misses cleanly and a retry lands lower.

The variant C2 (strength 10, offset 0.008) releases where intended. On open-fingered target dive states the close fraction is 0 at 5 cm and above, 0.17 at 4.5 cm, 0.77 at 4.3 cm and 1.0 from 4 cm down. For the tall training carton the release is near 6.1 cm (0.65 at 6.0 cm, 0.98 at 5.5 cm), which is just above the training median grasp height of 5.4 cm. Holds are almost untouched (upright near the floor 0.950 to 0.928 in training and 0.996 to 0.965 in the target; lifted and tipped-carton holds unchanged), and the stronger gate now beats every close command above the top. The one stretch I have only argued about and not measured with this variant is the hover after placement, where the gate forces the fingers fully open for hundreds of steps. I will measure it as an equilibrium shift: the consistent bias in the arm command caused by the edit plus open-finger readings, divided by the hover's own restoring stiffness obtained from displaced states. A shift of a centimetre or two at 14-27 cm from the carton is irrelevant; a large or unstable shift would mean the gate should be restricted to the start bin.

```python
def hover_states(d, nmax=1200, seed=3):
    X=[]
    for e in range(d['obs'].shape[0]):
        if not d['success'][e]: continue
        ps = d['phase_first_step'][e][4]; X.append(d['obs'][e][ps+20:].astype(np.float64))
    X = np.concatenate(X); 
    return X[np.random.RandomState(seed).choice(len(X), min(nmax,len(X)), replace=False)]
def hover_shift(d, name, Wnew):
    X = hover_states(d)
    c0 = cart_cmd(X, raw_out(Worig, X))*1000
    Xo = open_fingers(X); c1 = cart_cmd(Xo, raw_out(Wnew, Xo))*1000
    c1b = cart_cmd(X, raw_out(Wnew, X))*1000; c0o = cart_cmd(Xo, raw_out(Worig, Xo))*1000
    bias = (c1-c0).mean(0)
    K = np.zeros((3,3)); dlt=0.02
    for i in range(3):
        dv = np.zeros(3); dv[i]=dlt
        Xp,_,_ = displace(X, dv); Xm,_,_ = displace(X, -dv)
        K[:,i] = ((cart_cmd(Xp, raw_out(Worig, Xp)) - cart_cmd(Xm, raw_out(Worig, Xm)))*1000).mean(0)/(2*dlt)   # mm/step per m
    shift = -np.linalg.solve(K, bias)   # m
    print(name, 'n', len(X), '| mean cmd orig (mm/step)', np.round(c0.mean(0),2), '| typical |cmd| %.1f'%np.linalg.norm(c0,axis=1).mean())
    print('   consistent bias from edit + open fingers (mm/step):', np.round(bias,2), '| from weights only:', np.round((c1b-c0).mean(0),2), '| from open-finger readings only:', np.round((c0o-c0).mean(0),2))
    print('   hover stiffness matrix (per step):'); print(np.round(K/1000,3))
    print('   eigenvalues of stiffness:', np.round(np.linalg.eigvals(K/1000),3), '| predicted equilibrium shift (cm):', np.round(shift*100,2), '| norm %.2f cm'%(np.linalg.norm(shift)*100))
    gr = raw_out(Wnew, Xo)[:,7]; print('   gripper raw with edit in hover: max %.2f, close frac %.3f'%(gr.max(), (gr>0).mean()))
hover_shift(tg, 'TARGET hover, C2', C2); hover_shift(tr, 'TRAIN hover, C2', C2)
```