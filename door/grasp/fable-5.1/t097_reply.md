HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between the fingers opening and the eef arriving at the lever, so the still-half-open finger engages the lever and jams; the fix must make the fingers open earlier in the approach without disturbing the arm, which uses the finger state as a phase cue.

Two important results: (1) I had the sign reversed (that table shows the *closing* direction), but more importantly (2) the arm pathway depends strongly on the finger state during the approach (non-saturated arm actions change by 0.49 on average, 44% sign flips, joint 3 by +0.75…+1.26 if fingers are set open), i.e. the policy uses the closing fingers as a phase/clock signal — so "never close the gripper" would derail the approach and is rejected. The remaining option is to open earlier (around 9–12 cm instead of 6.5 cm) while keeping the initial close; the class-mean direction could not separate 6.5–12 cm from >12 cm, so I now scan individual h1 and h0 units for ones that already encode intermediate distance (Cohen's d between pre-open window and far phase, with their values in later phases), which could carry an "open earlier" contribution into a7 (h1 units directly via W2[7], h0 units via a dedicated h1 path).

```python
def cohen(a, b): return (a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var()) + 1e-9)
far, pre, opn, trn, pul, don = [phases[p] for p in ['far', 'preopen', 'open', 'turn', 'pull', 'done']]
rows = []
for u in range(256):
    rows.append((u, cohen(h1[pre, u], h1[far, u]), h1[far, u].mean(), h1[pre, u].mean(), h1[opn, u].mean(), h1[trn, u].mean(), h1[pul, u].mean(), h1[don, u].mean(), W['W2'][7, u]))
df1 = pd.DataFrame(rows, columns=['u', 'cohen', 'far', 'pre', 'open', 'turn', 'pull', 'done', 'w7'])
df1['absc'] = df1.cohen.abs()
print('h1 units best separating preopen from far:'); print(df1.sort_values('absc', ascending=False).head(10).round(2))
rows = []
for u in range(256):
    rows.append((u, cohen(h0[pre, u], h0[far, u]), h0[far, u].mean(), h0[pre, u].mean(), h0[opn, u].mean(), h0[trn, u].mean(), h0[pul, u].mean(), h0[don, u].mean()))
df0 = pd.DataFrame(rows, columns=['u', 'cohen', 'far', 'pre', 'open', 'turn', 'pull', 'done'])
df0['absc'] = df0.cohen.abs()
print('h0 units best separating preopen from far:'); print(df0.sort_values('absc', ascending=False).head(10).round(2))
# how does distance itself look vs time; which raw obs separate preopen from far best (normalised)
xn = x
rows = [(n, cohen(xn[pre, F[n]].mean(1) if False else xn[pre, F[n].start + i], xn[far, F[n].start + i])) for n in F for i in range(F[n].stop - F[n].start)]
```