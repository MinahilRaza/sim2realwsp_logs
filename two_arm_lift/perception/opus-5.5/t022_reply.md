HYPOTHESIS: The target's pot-position sensor adds a constant +0.0099 m world-x bias (plus σ≈2.9 mm white noise) to all pot-derived inputs. The policy servos onto the biased handle positions and closes about 0.8 cm off, causing missed and insecure grasps; fix A (b0 bias cancellation) removes this exactly.

The early matched-pair check behaves as predicted. In steps 0-10, while target and training states are still almost identical, fix A halves the systematic action difference from training (mean |Δ| 0.014 to 0.008, remainder noise). From t=10 on, fix A's actions deviate in the opposite direction to the original bias shift (a[2] +0.13, a[10] -0.14 vs -0.03 / +0.06 before). That is expected: those recorded states already contain the bias-driven drift, and the corrected policy now perceives the drift and steers back. Fix C (input-gain attenuation against noise) is a poor trade: α=0.9 distorts the trained actions by 0.034 rms to cut noise jitter only from 0.034 to 0.031, so I reject it. Before relying on "sensor is the only difference" I will test for a hidden physical change such as pot mass or grip friction. During steady holding the impedance controller's response, qdot_{t+1} = k·a + c·qdot + load term, should give the same per-joint load term in both environments if the 1.21 kg pot is unchanged. Matching load terms (within the configuration-driven spread) would confirm that only the sensor differs.

```python
def hold_fit(D, eps, arm):
    jv = 40 if arm==0 else 90; ac = 0 if arm==0 else 8
    out=[]
    for j in range(7):
        X=[];Y=[]
        for e in eps:
            o=D['obs'][e]; a=D['actions'][e]; ph=D['phases'][e]
            m = np.where(np.r_[False,(ph[:,2]&ph[:,3]&ph[:,5])[:-1]])[0]
            m = m[m<499]
            for t in m:
                X.append([a[t,ac+j], o[t,jv+j], 1.0]); Y.append(o[t+1,jv+j])
        X=np.array(X);Y=np.array(Y); c,_,_,_=lstsq(X,Y,rcond=None)
        out.append(np.r_[c,(Y-X@c).std(), len(Y)])
    return np.array(out)
for arm in [0,1]:
    a1 = hold_fit(tr, range(100), arm); a2 = hold_fit(tg, range(20), arm)
    print('arm',arm,'held+success: [k_a, c_qdot, const, resid, n]  TRAIN | TARGET')
    for j in range(7): print('  j',j, a1[j,:4].round(4), int(a1[j,4]), '|', a2[j,:4].round(4), int(a2[j,4]))
# steady holding action levels in matched successful pairs (t 300-500)
pairs=[(i,s) for i,s in enumerate(seeds_tg) if tg['success'][i] and tr['success'][s]]
mt=np.mean([tg['actions'][i,300:500].mean(0) for i,s in pairs],0); mr=np.mean([tr['actions'][s,300:500].mean(0) for i,s in pairs],0)
print('late-hold mean action target', mt.round(2)); print('late-hold mean action train ', mr.round(2))
print('train success in seeds 0-43:', tr['success'][:44].mean(), 'failures', np.where(~tr['success'][:44].astype(bool))[0])
```