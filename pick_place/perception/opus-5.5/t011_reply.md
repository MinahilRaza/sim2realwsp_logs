HYPOTHESIS: The target corrupts the carton-position sensor with a constant world-frame bias b ≈ (+0.015, +0.015, 0) m plus white noise (std ≈ 3 mm). milk_to_eef_pos is computed from the corrupted position, so the policy perceives the carton about 2 cm off its true location.

The reward-inversion check during carry is inconclusive. Even in training, where observations are exact, it leaves 1–1.5 cm residuals, probably because the reward's grasp test and the timing do not match my assumptions. I will use a cleaner test: the place and carry phase flags switch on exactly when the true carton centre crosses the compartment boundary. In training, the observed y at that crossing should straddle 0.035 m. In target, if the bias persists while the carton is moving, the observed y should straddle 0.050 m. After that I will run counterfactual forward passes on training observations: add b to milk_pos only, then to m2e only, then to both, and measure how much each changes the actions. That tells me which input pathway carries the harm.

```python
def crossing(o, ph, col=4):
    f = np.where(ph[:,col])[0]
    if not len(f): return None
    t=f[0]
    return o[t,7:10], o[t+1,7:10]  # before step t, after step t
print('compartment x in [-0.095,0.10], y in [0.035,0.28]')
for name,O,PH,idx in [('train',tr['obs'],tr['phases'],range(30)),('target',tgo,tg['phases'],range(20))]:
    ys=[]
    for e in idx:
        c=crossing(O[e],PH[e])
        if c is None: continue
        b,a=c
        if b[1]<0.035+0.03 and abs(a[0]-0.0)<0.09:  # likely crossing via y edge
            ys.append((b[1],a[1]))
    ys=np.array(ys)
    print(name, 'n',len(ys), 'y before', ys[:,0].round(3), '\n   y after', ys[:,1].round(3))
```