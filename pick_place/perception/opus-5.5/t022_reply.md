HYPOTHESIS: The target corrupts the carton-position sensor with a constant world-frame bias b = (0.015, 0.015, 0) m plus about 3 mm white noise. The policy follows the perceived carton position, so it misplaces the hand and fails or delays the grasp. Fix B (saved) cancels the bias inside the first layer.

The saved Fix B behaves as designed on the real target observations. Its actions match the original network fed bias-removed observations to within 0.0027 (arm) and 0.0023 (gripper) on average; the uncorrected policy differs by 0.070/0.038. On 1445 static pre-grasp target steps, the fixed network deviates from the noise-free truth by 0.015/0.025, the noise floor, while the original deviates by 0.096/0.078. Before finishing I must rule out a second, unrelated change in the target, such as arm, gripper or controller dynamics. To do that I will fit a simple linear model of the one-step joint and finger response to the commanded action on training transitions, as a data model only. I will compare its residuals on training and target transitions, restricted to steps without carton contact. Equal residual distributions would mean the dynamics are unchanged and the sensor corruption is the only difference. A systematic residual offset would reveal an additional change.

```python
open('/work/notes.md','a').write("""
## Results (runs 16-21)
- Taylor (Fix B) gripper-frame error RMS 1-1.5mm (max 8mm) vs const (Fix A) 9mm in x.
- Corrupted-train test (bias): mean |da| pre-grasp arm/grip: none 0.095/0.070, A 0.021/0.030, B 0.004/0.004; with noise B 0.018/0.021 = noise floor.
- Grasp window (+-15 steps): none 0.093/0.059, A 0.019/0.016, B 0.003/0.002; grip sign agree none 97.0%, A 99.0%, B 99.8%.
- B insensitive to q0 (home ref: 0.011/0.013); bias misestimate +-20% -> 0.02.
- Mechanism: at descent to grasp height target hand displaced +(0.0095,0.0175) m vs matched train.
- SAVED Fix B (W0,b0) -> /work/best_1. Target check: fixB(raw) vs orig(bias-removed) 0.0027/0.0023; static steps vs truth 0.015/0.025 (orig 0.096/0.078).
- Train env cost of B: ~0.095/0.073 pre-grasp (policy perceives -b there) -> train success will drop (reported only).
""")
from sklearn.linear_model import Ridge
def dyn_data(O, A, PH, nep):
    X=[];Y=[]
    for e in range(nep):
        o=O[e]; a=A[e]
        g = np.where(PH[e][:,1])[0]; g = g[0] if len(g) else 499
        t = np.arange(0, max(g-3,1))
        X.append(np.c_[a[t], o[t,14:21], o[t,35:42], o[t,60:64]])
        Y.append(np.c_[o[t+1,14:21]-o[t,14:21], o[t+1,60:62]-o[t,60:62]])
    return np.concatenate(X), np.concatenate(Y)
Xtr,Ytr = dyn_data(tr['obs'], tr['actions'], tr['phases'], 100)
Xtg,Ytg = dyn_data(tgo, tga, tg['phases'], 20)
m = Ridge(alpha=1e-6).fit(Xtr[::2],Ytr[::2])
rtr = Ytr[1::2]-m.predict(Xtr[1::2]); rtg = Ytg-m.predict(Xtg)
print('n train/target', len(Xtr), len(Xtg))
print('residual mean train', rtr.mean(0).round(5)); print('residual mean target', rtg.mean(0).round(5))
print('residual std train', rtr.std(0).round(5)); print('residual std target', rtg.std(0).round(5))
```