HYPOTHESIS: the policy is hypersensitive to the cube's tilt. The cube_quat x and y components (tilt about horizontal axes) have a tiny normalisation std, because the cube is flat in almost all training data. So any cube tilt (after a knock, a drop, or when the cube is pinched at an edge) becomes a −5σ to −8σ input. That pushes the policy out of distribution, and in the stuck states it holds a7 at +0.5 to +1 with the arm frozen.

The evidence is that zeroing only the cube_quat group in the stuck states flips a7 to −0.65 or −0.04 and wakes the arm (|a| 0.5–0.66), while zeroing other groups does nothing. The target's contact physics tilts the cube more often.

I need to quantify this. First the normalisation std of the four quaternion channels. Then how often the normalised q_x and q_y are large in train vs target by phase. Then how much the actions change on normal (non-tilted) states when q_x and q_y are set to their mean, which tells me whether the policy needs these channels for normal operation.

```python
print('obs_mean cube_quat', NORM['obs_mean'][3:7].round(4), ' sd', sd[3:7].round(4))
def qnorm(O): return normalize(O.reshape(-1,60)).reshape(O.shape)[...,3:7]
qtr = qnorm(TR_O); qtg = qnorm(TG_O)
for lo,hi in [(0,80),(80,150),(150,500)]:
    a=np.abs(qtr[:,lo:hi,0:2]).max(-1).ravel(); b=np.abs(qtg[:,lo:hi,0:2]).max(-1).ravel()
    print(f'steps {lo}-{hi}: max|norm q_xy| pcts [50,90,99] train', np.percentile(a,[50,90,99]).round(1), ' target', np.percentile(b,[50,90,99]).round(1), ' frac>3sigma tr %.3f tg %.3f'%((a>3).mean(), (b>3).mean()))
# tilt (deg) <-> normalized q: relation
Otr = TR_O.reshape(-1,60); tl = tilt_deg(Otr[:,3:7]); qq = np.abs(normalize(Otr)[:,3:5]).max(1)
for lo,hi in [(0,1),(1,3),(3,6),(6,12),(12,30),(30,90)]:
    m=(tl>=lo)&(tl<hi); print(f'tilt {lo}-{hi} deg: frac of steps {m.mean():.3f}, median max|norm q_xy| {np.median(qq[m]):.1f}')
# effect of zeroing q_x,q_y (normalized) on actions in train states, by tilt bin
x_tr = normalize(Otr); a_base = act_x(x_tr)[0]
x_z = x_tr.copy(); x_z[:,3:5]=0.0; a_z = act_x(x_z)[0]
dd = np.abs(a_z-a_base)
for lo,hi in [(0,1),(1,3),(3,6),(6,12),(12,30),(30,90)]:
    m=(tl>=lo)&(tl<hi); print(f'tilt {lo}-{hi}: mean|da7| {dd[m,7].mean():.3f}  mean|da arm| {dd[m,:7].mean():.3f}  n={m.sum()}')
del Otr, x_tr, x_z; gc.collect()
```