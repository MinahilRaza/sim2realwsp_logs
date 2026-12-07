HYPOTHESIS: in the target environment the cube is physically larger (a resting height about 3.5 mm higher and a wider held grip) while the success height stays at z > 0.84 m. The policy's learned grasp and lift were shaped around the 2.0-2.2 cm cubes, so grasp height and gripper behaviour no longer fit.

The reward and success flags match the recorded observations exactly, so the +3.5 mm cube z is not a sensor bias: the cube really rests higher. The held finger width is also about 0.050 m in the target against 0.042 m in training, which fits a bigger cube. I'll test this by estimating the half-size per episode from the resting height and from the held finger width, in both environments. I'll also look at the cube quaternion and at the arm and finger heights over time.

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
def rest_half(o):  # median cube z over steps 10..40 (before any contact) - 0.8
    return np.median(o[:,10:40,2],axis=1)-0.80
hs_tr = rest_half(o_tr); hs_tg = rest_half(o_tg)
print('train half-size range', hs_tr.min(), hs_tr.max(), hs_tr.mean())
print('target half-size est (rest z)', hs_tg.round(4))
print('target - train matched', (hs_tg-hs_tr[:20]).round(4))
print('ratio', (hs_tg/hs_tr[:20]).round(3))
# held width: when cube is lifted (is_success) and fingers closed: median of |q1|+|q2|, steps where cz>0.84
def held_width(o, s):
    out=[]
    for e in range(len(o)):
        m = s[e]
        if m.sum()>20:
            w = (o[e,:,56]-o[e,:,57])[m]
            out.append(np.median(w))
        else: out.append(np.nan)
    return np.array(out)
w_tr = held_width(o_tr, s_tr); w_tg = held_width(o_tg, s_tg)
print('train: width/2 - halfsize (held) mean', np.nanmean(w_tr/2-hs_tr), 'std', np.nanstd(w_tr/2-hs_tr))
print('target: width/2 - halfsize_est', (w_tg/2-hs_tg).round(4))
print('target held width/2', (w_tg/2).round(4))
# Final result: cz over lifted phase mean, eef z
for name,o,s in [('tr',o_tr[:20],s_tr[:20]),('tg',o_tg,s_tg)]:
    ez = np.array([np.median(o[e,:,47][s[e]]) if s[e].sum()>20 else np.nan for e in range(20)])
    cz = np.array([np.median(o[e,:,2][s[e]]) if s[e].sum()>20 else np.nan for e in range(20)])
    print(name,'median eef z when lifted', ez.round(3)); print(name,'median cz when lifted', cz.round(3))
```