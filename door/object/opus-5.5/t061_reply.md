HYPOTHESIS: The target handle has a return spring that the training handle lacks. The policy's turning drive depends on a distributed "lever held" representation, read from finger width/asymmetry and the eef-handle offset, that the spring disrupts. Without that signal the policy pushes weakly, the lever escapes and springs back, and the policy never reaches its pulling phase.

The gap in turning strength between target and matched training states is spread over many second-layer units: the 40 largest contributors explain about 85% of it and no single unit dominates. So unit-level surgery is not the right handle; the fix should act at the input pathway (what the policy reads) or at the output pathway (how strongly it acts). Because finger readings are the strongest single input factor, I need to know whether the target fingers close because of the policy's own commands, which a fix could change, or regardless of them. I will characterise the finger servo from steps where the fingers are clearly not touching anything (symmetric, gripper far from the handle). I will regress each finger's step change on the command (sign and magnitude) and on its current position. A clean sign-integration or proportional model would tell me what command pattern keeps the fingers open.

```python
f1 = otr[:,:,gq][...,0]; f2=otr[:,:,gq][...,1]
d_all = np.linalg.norm(otr[:,:,S('handle_to_eef_pos')],axis=-1)
symm = np.abs(f1+f2)<0.0005
free = symm[:,:-1]&symm[:,1:]&(d_all[:,:-1]>0.08)&(f1[:,:-1]>0.003)&(f1[:,:-1]<0.037)
df1 = np.diff(f1,axis=1)[free]; c = atr[:,:-1,7][free]; cprev = atr[:,:-2,7]; 
print('free steps', free.sum())
for lo,hi in [(-1,-0.5),(-0.5,-0.1),(-0.1,0),(0,0.1),(0.1,0.5),(0.5,1)]:
    s=(c>=lo)&(c<hi); 
    if s.sum(): print(f'cmd[{lo},{hi}) n={s.sum():4d} df1 mean {df1[s].mean():+.5f} sd {df1[s].std():.5f}')
# dependence on command history: correlate df1 with lagged commands
A_lag = np.stack([atr[:,k:500-1-(3-k) if False else None,7] for k in range(1)],0)
idx = np.argwhere(free)
for lag in range(0,6):
    cl = np.array([atr[e, t-lag, 7] if t-lag>=0 else 0 for e,t in idx])
    print('lag',lag,'corr(df1, cmd_{t-lag})', np.corrcoef(df1, cl)[0,1].round(3), ' corr with sign', np.corrcoef(df1, np.sign(cl))[0,1].round(3))
```