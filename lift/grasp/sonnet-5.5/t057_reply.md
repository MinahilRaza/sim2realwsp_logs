HYPOTHESIS: the target changes only the contact physics (the free finger and arm motion is identical to ~1e-5). The gripper's hold on the cube is weaker or looser there. Failures come from the policy's noisy, partly random a7 and its high or early closes meeting that weaker hold.

The previous result shows that a7 near closing is only weakly driven by gz. +1 cm in gz moves a7 by 0.037, while cube_pos[0], joint_acc[3] and joint_vel[2] move it much more, and the spread at fixed gz is ±0.45.

To test whether the hold is looser in the target, I'll compare matched pairs (same cube): the finger sum fs = f₊ − f₋ and its asymmetry during the hold (steps 200–400), the cube tilt, and the fraction of hold time with a7 < 0. A looser or weaker grip would show a larger fs for the same cube.

```python
rows=[]
for e in range(20):
    for nm_, O, A in (('tr',TR_O,TR_A),('tg',TG_O,TG_A)):
        z = O[e,200:400,2]; held = z>0.84
        if held.mean()<0.8: continue
        o = O[e,200:400]
        fs = (o[:,56]-o[:,57])*1000
        rows.append((e,nm_,fs.mean(),fs.std(),((o[:,56]+o[:,57])*1000).mean(), tilt_deg(o[:,3:7]).mean(), o[:,8].mean()*100, A[e,200:400,7].mean(), (A[e,200:400,7]<0).mean(), (o[:,9].mean()*100)))
df = pd.DataFrame(rows, columns=['ep','env','fs','fs_std','f_asym','tilt','gy','a7','frac_a7neg','gz'])
pv = df.pivot(index='ep', columns='env')
d = (pv.xs('tg',axis=1,level=1)-pv.xs('tr',axis=1,level=1)).dropna()
print(pv.round(2).to_string())
print('paired diff tg-tr mean:\n', d.mean().round(3).to_string()); print('n pairs', len(d))
print('t-stat fs', (d.fs.mean()/(d.fs.std()/np.sqrt(len(d)))).round(2), ' a7', (d.a7.mean()/(d.a7.std()/np.sqrt(len(d)))).round(2))
```