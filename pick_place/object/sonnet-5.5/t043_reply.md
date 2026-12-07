HYPOTHESIS: The target carton is about 3.8 cm shorter, and the policy's anticipatory close fires at the training hand height. In the target the fingers therefore often pinch the gable top or slip.

The code above shows what the existing candidates are:
- **P** feeds a shifted carton height into layer 0. It barely changes behaviour, which matches the earlier finding that the network has no carton-height pathway.
- **gateA / gate2** repurpose layer-0 unit 88 (and 222) and layer-1 unit 82. They hold the gripper open while the hand is above "carton top + s0", with the top computed as 2·mz − 0.80.
- gate2 also turns the gate off once the carton is out of the start bin, using its y position.

I don't yet know how WA2, WA2b and WB were parameterised, so I will compare them against the original weights to recover the edited units and their values. I will then append the builder definitions to the notes so they survive another restart.

```python
def diff_summary(Wn, label):
    out=[]
    for k in NAMES:
        d = np.asarray(Wn[k],float)-np.asarray(Worig[k],float)
        nz = np.argwhere(np.abs(d)>1e-12)
        if len(nz)==0: continue
        rows_ = sorted(set(nz[:,0].tolist())) if d.ndim==2 else sorted(set(nz.ravel().tolist()))
        cols_ = sorted(set(nz[:,1].tolist())) if d.ndim==2 else []
        out.append(f'{k}: n={len(nz)} rows={rows_[:12]}{"..." if len(rows_)>12 else ""} cols={cols_[:12]}{"..." if len(cols_)>12 else ""}')
    print(label, '|', ' ; '.join(out))
for nm in ['WP','WA','WA2','WA2b','WB']:
    diff_summary(globals()[nm], nm)
for nm in ['WA2','WA2b','WB']:
    Wn=globals()[nm]; print(nm, 'b0[88]',Wn['b0'][88],'b0[222]',Wn['b0'][222],'W1[82,88]',Wn['W1'][82,88],'W1[82,222]',Wn['W1'][82,222],'b1[82]',Wn['b1'][82],'W2[7,82]',Wn['W2'][7,82])
print('s0',s0 if 'globals' else None, 's1', s1, 'cond-ish vars: mode',mode, 'which',which)
```