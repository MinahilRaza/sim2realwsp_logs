HYPOTHESIS: The target handle has a much stronger return spring or resistance, which pushes the compliant arm back, so the policy's learned push falls well short and must be made stronger during turning and pulling, most of all on the elbow and upper-arm joints 2 and 3.

Run 18 showed that reading-based edits recover only part of the target push, while an arm gain gets closest to the training turn pattern (L1 1.03). After the gain, joints 2 and 3 remain well below the training push, and those are the joints least involved in reach. A rough check of the approach loop gain (about 0.04 per step) suggests doubling or tripling the gain is far from unstable. I'll now compare uniform and joint-grouped gains offline. The checks are per-episode consistency across all 20 target episodes, the direction change on training rollouts (cosine against the original actions), and the side effects on training reach.

```python
def make_G(G):
    Wc = {n: Worig[n].copy() for n in NAMES}
    for r,gv in enumerate(G):
        Wc['W2'][r] *= gv; Wc['b2'][r] *= gv
    return Wc
def eval_cand(Wc, tag):
    a_tg = clipped(Wc, O_tg); a_tr = clipped(Wc, Otr_s); a_tr0 = clipped(Worig, Otr_s); a_tg0 = clipped(Worig, O_tg)
    per_ep = np.abs(a_tg[:,100:160,:7].mean(1) - ref[None,:]).sum(1)
    per_ep0= np.abs(a_tg0[:,100:160,:7].mean(1) - ref[None,:]).sum(1)
    num = (a_tr[:,:,:7]*a_tr0[:,:,:7]).sum(-1); den = np.linalg.norm(a_tr[:,:,:7],axis=-1)*np.linalg.norm(a_tr0[:,:,:7],axis=-1)+1e-9
    cos = num/den
    print(f'{tag:20s} per-ep L1 TG turn: mean {per_ep.mean():.2f} (orig {per_ep0.mean():.2f}) max {per_ep.max():.2f} | frac eps improved {np.mean(per_ep<per_ep0):.2f}'
          f' | TR cos reach {cos[:,:60].mean():.3f} turn {cos[:,60:130].mean():.3f} pull {cos[:,130:250].mean():.3f}'
          f' | dTR reach {np.abs(a_tr[:,:60,:7]-a_tr0[:,:60,:7]).mean():.3f}')
    print('      TG turn mean', a_tg[:,100:160,:7].mean((0,1)).round(2), ' TG pull mean', a_tg[:,130:250,:7].mean((0,1)).round(2), ' TR pull orig', a_tr0[:,130:250,:7].mean((0,1)).round(2))
eval_cand(Worig,'original')
eval_cand(make_G([2.5]*7),'uniform 2.5')
eval_cand(make_G([2,2,3.5,3.5,2,2,2]),'grouped 2/3.5')
eval_cand(make_G([2,2,4,4,2,2,2]),'grouped 2/4')
eval_cand(make_G([2.5,2.5,4,4,2.5,2.5,2.5]),'grouped 2.5/4')
```