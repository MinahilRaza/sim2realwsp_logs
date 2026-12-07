HYPOTHESIS: The target handle has a stronger restoring torque (spring/friction) but the same geometry. As the turn proceeds the extra resistance makes the lever escape from between the open fingers, the fingers close, and the eef drifts 2-3 cm off. The policy reads that offset and the narrow width as "not holding the handle" and weakens its turning and pulling actions, which feeds back into further slipping.

The handle and door kinematics are identical in both environments. At handle angle 0.6 the handle site moves by [0.021, ±0.003, -0.070] m in both, and door displacement versus hinge angle also matches. So the lever geometry is unchanged and the difference must be in forces or contact.

Next I want to time exactly when the lever is lost: does it ever sit between the fingers in the target, or does engagement differ from the start? Finger asymmetry is the contact indicator (above 2 mm means the lever is pressing one finger), and I will print it over steps 20-160 for matched episodes. If the target shows asymmetry early that disappears mid-turn, the lever slips out under load, which points to a turn-strength problem. If it never appears, the initial engagement differs, which points to an approach/grasp problem.

```python
def asym(o): return o[:,:,gq][...,0]+o[:,:,gq][...,1]
t=np.arange(20,170,6)
print('t      ', t)
for e in [0,3,13,9,1]:
    for name,o in [('tr',otr),('tg',otg)]:
        print(f'ep{e:2d} {name} asym*1000', (asym(o)[e,t]*1000).round(0).astype(int), ' hq', o[e,t[::4],hq][:,0].round(2))
# fraction of turning-phase steps with asym>2mm by hq bin
for name,o in [('train',otr),('target',otg),('tg succ',otg[[1,19]])]:
    h=o[:,:,hq][...,0]; a_=np.abs(asym(o))>0.002; hgv=o[:,:,hg][...,0]
    print(name, [ (lo, round(a_[(h>=lo)&(h<hi)&(hgv<0.05)].mean(),2)) for lo,hi in [(0.02,0.2),(0.2,0.5),(0.5,0.8),(0.8,1.1)] ])
```