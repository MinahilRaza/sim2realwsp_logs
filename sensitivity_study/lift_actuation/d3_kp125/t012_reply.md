HYPOTHESIS: A 3-step (150 ms) action delay plus a 1.22 times stronger arm response destabilise the policy's feedback loop (a limit cycle near 1.3 Hz). The cause is an overly high feedback gain for that delay; adding a velocity-based predictor is not the cure.

The predictor test refutes my idea B for the 150 ms predictor: on the target plant it makes the approach spectral radius worse (1.18 to 1.29) and also destabilises the training plant (d0 1.09). It adds gain at high frequency. Output scaling works in the right direction: the radius falls from 1.18 (s = 1) to 1.13 (s = 0.82) and 1.06 (s = 0.6). The loop gain is therefore the problem. I will split the gain into the position part Kq and the velocity part Kv, to see which one destabilises the delayed loop, and check at several strengths. I will also test s down to 0.2. If reducing Kv (velocity-feedback gain) or the whole arm gain brings the radius below 1 on both approach and hold states while keeping the training plant stable, that identifies the component to edit.

```python
def specs_scaled(W,ob,C,delay,fq=1.0,fv=1.0):
    Kq,Kv=gainK(W,ob); r=[]
    for i in range(len(ob)): r.append(np.abs(np.linalg.eigvals(closed(Kq[i]*fq,Kv[i]*fv,C,delay))).max())
    return np.array(r)
obH=sets['hold'][::2]; obA=sets['approach'][::2]
print('rows: fq (gain on q); cols fv=1,0.5,0.25,0')
for fq in (1,0.7,0.5,0.35,0.25,0.15):
    print('fq',fq,'hold d3',[round(float(np.median(specs_scaled(P,obH,ctg,3,fq,fv))),3) for fv in (1,0.5,0.25,0)],'approach d3',[round(float(np.median(specs_scaled(P,obA,ctg,3,fq,fv))),3) for fv in (1,0.5,0.25,0)])
for s in (0.5,0.4,0.3,0.2):
    W=edit(0,s,0); print('s',s,'hold d3',round(float(np.median(specs(W,obH,ctg,3)[0])),3),'hold d0',round(float(np.median(specs(W,obH,ctr,0)[0])),3),'approach d3',round(float(np.median(specs(W,obA,ctg,3)[0])),3))
```