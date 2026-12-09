HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag; the remaining static error behaves like an unexecuted nose-down body pitch (tip high in proportion to forward distance).

The pitch-shaped aim correction beats a constant offset. At 0.025 per metre of forward distance (about 1.4 degrees) new goals reach 192/200 and 150/150 and far goals 60/100, with the library unchanged at 93/96. It also brings goal 0 to 4.8 cm, while the constant offsets leave it above 5 cm or cost library goals. Far goals still stop short in x (median 1.6 cm), so I will check a small forward stretch of the perceived goal for distant x, and re-check the error-gain choice with the aim correction in place. I will keep the stretch only if near and library goals are not harmed.

```python
def edit_stretch(W, kx, x0=0.8):
    # network perceives goal x' = x + kx (x - x0), err5_x' = err5_x + 5 kx (x - x0)
    W={n:v.copy() for n,v in W.items()}
    W0=W['W0']
    for h_ in range(6):
        t_c=cols_of('tgt',[h_]); e_c=cols_of('err',[h_])
        s = kx*(W0[:,t_c[0]] + 5*W0[:,e_c[0]])
        W0[:,t_c[0]] += s
        W['b0'] = W['b0'] - s*x0
    return W
base_k=edit_pitchaim(Dg,0.025)
aim_eval(base_k,'aim k=.025')
for kx in [0.02,0.04]:
    aim_eval(edit_stretch(base_k,kx,0.8), f'+ x-stretch {kx} about 0.8')
for g in [1.2,1.25,1.35]:
    aim_eval(edit_pitchaim(edit_err(g,Dw),0.025), f'err{g} aim .025')
```