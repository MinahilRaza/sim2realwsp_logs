HYPOTHESIS: The weaker target fingers are pinned by the lever under the policy's "advance" push. The policy keeps pushing because it reads aperture only from finger 2, which gives deep jams. The one-sided grip in hold reads as "closed" and weakens the pull.

The quasi-static loop is suggestive but not trustworthy yet. It reproduces the recorded original-policy stalls in ep5 and ep7, but it predicts that ep9 would open fully, whereas finger 1 actually stayed at 0 for 240 steps. ep9's push is mainly along local x (-37), a feature the 2-D model ignores. Taken at face value, A1 alone gives partial reopening (26-34 mm) and A1+C0.7 full reopening. Part of C's apparent benefit, though, is a z side effect of my minimum-norm projection, not a pure lateral reduction. I will refit the descriptive model with x push and the current finger-1 position as extra features. Then I will validate it on the original policy against the recorded outcomes: stalls in ep5, ep7 and ep9; reopening within about 10 steps in ep16 and ep6. Only if the model reproduces those five recorded cases will I use its candidate predictions as evidence. I also build C', a pure local-y version of C (oblique projection that changes only the lateral eef displacement), so the lateral effect can be separated from the z side effect.

```python
Xm3 = np.c_[d_tg['lat'].values/10.0, d_tg['z'].values/5.0,
            np.array([cmd_local(Otg, Atg, e, t)[0]*1000 for e, t in zip(d_tg.ep, d_tg.t)])/10.0,
            d_tg['q1'].values/10.0]
knn3 = KNeighborsRegressor(n_neighbors=15, weights='distance').fit(Xm3, d_tg['dq1'].values)
def quasi_static3(state, Wd, steps=150):
    s = state.copy(); q1v = s[60]; hist = []
    for k in range(steps):
        s[60] = q1v
        c = cmd_local_batch(s[None], act(s[None], Wd))[0]
        dq = max(0.0, knn3.predict(np.array([[c[1]/10.0, c[2]/5.0, c[0]/10.0, 1000*q1v/10.0]]))[0]) / 1000.0
        q1v = min(0.040, q1v + dq); hist.append((q1v, c[0], c[1], c[2]))
    return np.array(hist)
# C': oblique projection changing only local-y eef displacement
JtJ_inv = np.linalg.inv(Jt.T @ Jt); v_ = Jt @ JtJ_inv @ y_w; w_ = Jt @ y_w
print('w.v =', round(float(w_ @ v_), 4))
def build_Cp(k, W=Wor):
    Wd = {kk: vv.copy() for kk, vv in W.items()}
    M = np.eye(7) - (1-k) * np.outer(v_, w_)
    Wd['W2'][:7] = M @ W['W2'][:7]; Wd['b2'][:7] = M @ W['b2'][:7]
    return Wd
W_Cp = build_Cp(0.7); W_A1Cp = build_Cp(0.7, W_A1)
jam_report(W_Cp, "C'0.7   "); jam_report(W_A1Cp, "A1+C'0.7")
cands = {'orig': Wor, 'A1': W_A1, 'A1+C0.7': W_A1C, "C'0.7": W_Cp, "A1+C'0.7": W_A1Cp}
for e, t in [(5,100),(5,200),(7,60),(9,120),(16,44),(6,50)]:
    out=[]
    for nm_, Wd_ in cands.items():
        h_ = quasi_static3(Otg[e,t], Wd_)
        t36 = int(np.argmax(h_[:,0] >= 0.036)) if (h_[:,0] >= 0.036).any() else -1
        out.append(f'{nm_}: {1000*h_[-1,0]:4.1f}mm t36={t36}')
    print(f'ep{e} t{t} q1 {1000*Otg[e,t,60]:.1f} ->', ' | '.join(out))
```