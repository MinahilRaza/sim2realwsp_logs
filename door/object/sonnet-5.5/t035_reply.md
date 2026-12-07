Reading-based edits give only partial gains: the best, "fingers read more open", brings L1 distance to the training turn pattern from 1.84 to 1.37, and it also shifts the training reach actions by 0.14. Arm gain gets to 1.03. After the gain, joints 2 and 3 (elbow and upper arm) stay well below the training push (0.29 and 0.50 against 0.66 and 0.80), and they are exactly the joints least involved in reach, since joint 2 is saturated at -1.5 there. A rough stability check helps here. In the final approach the training distance shrinks only about 4% per step (d: 0.056→0.044→0.032 over t=40-50, a loop gain around 0.04 per step), so doubling or tripling the arm gain stays far from instability. I'll now compare uniform gain with a joint-grouped gain (joints 2,3 boosted more) offline, on per-episode consistency across all 20 target episodes, direction change in training (cosine against the original action), and side effects on the training reach.

```python
def make_G(G):
    Wc = {n: Worig[n].copy() for n in NAMES}
    for r,gv in enumerate(G):
        Wc['W2'][r] *= gv; Wc['b2'][r] *= gv
    return Wc
def eval_cand(Wc, tag):
    a_tg = clipped(Wc, O_tg); a_tr = clipped(Wc, Otr_s); a_tr0 = clipped(Worig, Otr_s); a_tg0 = clipped(Worig, O_tg)
    # per-episode L1 distance of target turn-window mean action to the train mean pattern
    per_ep = np.abs(a_tg[:,100:160,:7].mean(1) - ref[None,:]).sum(1)
    per_ep0= np.abs(a_tg0[:,100:160,:7].mean(1) - ref[None,:]).sum(1)
    # direction change in train: cosine between edited and original actions when original |a| big
    num = (a_tr[:,:,:7]*a_tr0[:,:,:7]).sum(-1); den = np.linalg.norm(a_tr[:,:,:7],axis=-1)*np.linalg.norm(a_tr0[:,:,:7],axis=-1)+1e-9
    cos = num/den
    print(f'{tag:26s} per-ep L1 TG turn: mean {per_ep.mean():.2f} (orig {per_ep0.mean():.2f}) max {per_ep.max():.2f} | frac eps improved {np.mean(per_ep<per_ep0):.2f}'
          f' | TR cos reach {cos[:,:60].mean():.3f} turn {cos[:,60:130].mean():.3f} pull {cos[:,130:250].mean():.3f}'
          f' | dTR reach {np.abs(a_tr[:,:60,:7]-a_tr0[:,:60,:7]).mean():.3f}')
    print('      TG turn mean', a_tg[:,100:160,:7].mean((0,1)).round(2), ' TG pull mean', a_tg[:,130:250,:7].mean((0,1)).round(2), ' TR pull orig', a_tr0[:,130:250,:7].mean((0,1)).round(2))
eval_cand(Worig,'original')
eval_cand(make_G([2.5]*7),'uniform 2.5')
eval_cand(make_G([2,2,3.5,3.5,2,2,2]),'grouped 2/3.5')
eval_cand(make_G([2,2,4,4,2,2,2]),'grouped 2/4')
eval_cand(make_G([2.5,2.5,4,4,2.5,2.5,2.5]),'grouped 2.5/4')
```