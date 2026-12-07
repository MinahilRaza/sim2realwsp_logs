HYPOTHESIS: in the target the cube tilts much more during the grasp phase (steps 80–150: the 99th percentile of normalised |q_xy| is 6.3σ vs 2.8σ in train, and the fraction above 3σ is 2.9% vs 0.6%). The policy reads cube tilt, via the near-constant cube_quat x and y inputs, as if it were meaningful task state. Large tilts push its a7 and arm actions out of distribution, and when the cube ends up lying tilted on the table the policy freezes in the stuck state.

Candidate edit A is to make the first layer ignore (or strongly attenuate) the cube_quat x and y columns, W0[:, 3:5]. Before saving, I'll check on forward passes that it releases the stuck states, with a7 → negative and the arm active. I'll also check that normal untilted behaviour barely changes, using the per-phase action change on train and target, and look at what it does to the target failures (eps 6, 16).

```python
def act_with_W0cols(x, cols, scale):
    h0=np.tanh((x*np.where(np.isin(np.arange(60),cols),scale,1.0))@W['W0'].T+W['b0'])
    h1=np.tanh(h0@W['W1'].T+W['b1']); return np.clip(h1@W['W2'].T+W['b2'],-1,1)
cases = [('tg',15,325),('tr',22,413),('tr',57,348),('tr',65,346),('tr',89,409)]
print('stuck states: a7 / mean|arm| for scale of q_x,q_y inputs')
for sc in [1.0,0.5,0.25,0.0]:
    out=[]
    for nm_,e,t in cases:
        O = TG_O if nm_=='tg' else TR_O
        a=act_with_W0cols(normalize(O[e,t])[None],[3,4],sc)[0]
        out.append(f'{a[7]:+.2f}/{np.abs(a[:7]).mean():.2f}')
    print(f'scale {sc}:', ' '.join(out))
# per-phase mean |da| on train (all 100 eps) and target (20), scale 0
def phase_delta(O, sc):
    x = normalize(O.reshape(-1,60)); a0_ = act_x(x)[0]; a1_ = act_with_W0cols(x,[3,4],sc)
    d = np.abs(a1_-a0_).reshape(O.shape[0],500,8)
    return d
for nm_,O in (('train',TR_O),('target',TG_O)):
    d = phase_delta(O,0.0)
    print(nm_, ' '.join(f'[{lo}-{hi}] a7 {d[:,lo:hi,7].mean():.3f} arm {d[:,lo:hi,:7].mean():.3f}' for lo,hi in [(0,80),(80,120),(120,200),(200,500)]))
# target failing eps: recorded vs edited actions over key windows
for e,(lo,hi) in {6:(80,130),16:(80,130),15:(85,150)}.items():
    x = normalize(TG_O[e,lo:hi]); a0_=act_x(x)[0]; a1_=act_with_W0cols(x,[3,4],0.0)
    print(f'target ep{e} steps {lo}-{hi}: mean a7 orig {a0_[:,7].mean():+.2f} -> edit {a1_[:,7].mean():+.2f}; mean|arm| {np.abs(a0_[:,:7]).mean():.3f}->{np.abs(a1_[:,:7]).mean():.3f}; max norm q_xy {np.abs(x[:,3:5]).max():.1f}')
```