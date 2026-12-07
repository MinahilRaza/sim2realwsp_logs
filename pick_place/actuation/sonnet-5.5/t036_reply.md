HYPOTHESIS: the early release in target ep 13 is driven by the same velocity-gate deficiency as the early close, so the rescaled policy should keep a7 positive for longer there.

The last block only checked which files exist; the edits are saved in /work/best_1 for W0, b0, W2 and b2, and W1, b1 stay original. Now I decompose a7 around the release in target ep 13 and in the matched training episode 13. For each step I print the original pre-clip a7, the candidate-A value on the same observation, and the group-ablation contributions of the original network. If the velocity group is what turns a7 negative at x of about 0.17, and the candidate keeps a7 positive longer there, that supports the unified explanation.

```python
import numpy as np
Wcur = current_weights()
def decomp2(O,ep,t0,t1,step,tag):
    o=O[ep,t0:t1:step]; full=a7_pre(W,o); cand=a7_pre(Wcur,o)
    cols=[]
    for g,c in groups_a7.items():
        X=o.copy(); X[:,c]=OBS_MEAN[c]; cols.append(full-a7_pre(W,X))
    print(tag,f'ep{ep}: t | a7pre orig | a7pre candA | ablation contrib vel acc gqvel gqpos m2e milk jpos eef | milk_xy  mean|jvel|')
    for k,t in enumerate(range(t0,t1,step)):
        print(f' {t:3d} | {full[k]:+.2f} | {cand[k]:+.2f} | '+' '.join(f'{cols[i][k]:+.2f}' for i in range(len(cols)))+f' | ({o[k,7]:+.2f},{o[k,8]:+.2f}) {np.abs(o[k,35:42]).mean():.3f}')
decomp2(O_tg,13,214,246,2,'TARGET')
decomp2(O_trall,13,148,168,1,'TRAIN')
```