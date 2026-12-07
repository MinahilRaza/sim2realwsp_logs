HYPOTHESIS: The gripper fingers behave differently in the target, and the policy loses the handle at about 0.9 rad. The fingers are always perfectly symmetric (f1 = -f2) and sit at 0.012-0.03 m instead of being fully open (0.04 m) or pushed asymmetrically by the handle as in training. The handle slips out and springs back.

Matched episodes 2 and 9 show the policy reaching and starting to turn the handle normally in the target. Then, at about 0.9 rad, the distance to the handle grows from 0.03 to 0.054-0.09 m and the handle falls back to 0.

The finger readings differ in two ways:
- **Asymmetry:** in training one finger is often pushed by the handle (e.g. 0.031/-0.002), but in the target the two fingers are always exactly mirrored.
- **Opening:** for similar negative (open) commands, target fingers sit around 0.02 m where training fingers sit at 0.04 m.

Now I will quantify how the fingers respond to the command in both environments. That includes finger asymmetry, the finger position reached for a given command history, the range, and the speed of response. This will separate a changed gripper model from contact effects. If the target shows a consistent, contact-independent change (e.g. a different speed or range, or coupled fingers), that is the environment difference; if the differences only appear in contact, it is more likely a handle or friction change.

```python
def grip_stats(o, a, name):
    f = o[:,:,gq]; asym = np.abs(f[...,0]+f[...,1]); w = f[...,0]-f[...,1]
    print(name, 'asym max', asym.max().round(4), 'asym>2mm frac', (asym>0.002).mean().round(3),
          'width pct', np.percentile(w,[1,10,50,90,99]).round(4))
    # integrated sign model: g_{t+1} = clip(g_t + 0.2*sign(a)) ... examine finger response vs command
    dw = np.diff(w,axis=1); cmd = a[:,:-1,7]
    for lo,hi in [(-1,-0.5),(-0.5,-0.05),(0.05,0.5),(0.5,1)]:
        sel = (cmd>=lo)&(cmd<hi)
        print(f'   cmd[{lo},{hi}) n={sel.sum()} mean dwidth/step {dw[sel].mean():.4f} width mean {w[:,:-1][sel].mean():.4f}')
grip_stats(otr, atr, 'TRAIN'); grip_stats(otg, atg, 'TARGET')
# free-space (far from handle) response: steps 0-30 where no contact
for name,o,a in [('TRAIN',otr[m],atr[m]),('TARGET',otg,atg)]:
    w = o[:,:,gq][...,0]-o[:,:,gq][...,1]
    print(name,'ep0 width t0..40', w[0,:41:2].round(4))
    print(name,'ep0 grip cmd t0..40', a[0,:41:2,7].round(2))
```