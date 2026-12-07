HYPOTHESIS: the cube is heavier in the target environment (roughly twice the training mass), so the same hold actions no longer support it: the arm sags, the cube creeps down between the fingers about twice as fast, and the held height drifts towards or below the 0.84 m threshold.

The last run showed that during the hold in the target the cube slides down in the grip roughly twice as fast as in training (for example episode 1: -4.0 mm vs -2.5 mm over 350 steps; episodes 5, 7, 9, 11, 14, 19 show about 2x as well). In training the policy compensates by raising the arm slightly, so cube height stays flat; in the target the arm itself sinks (joint 1 drifts from 0.762 to 0.789 rad in episode 1 even though the mean a1 is more negative, i.e. more "up", than in training) and cube height falls steadily, reaching 0.8431 at the last step. That is the signature of an unmodelled extra load on the lifting joints rather than a perception problem. To test it quantitatively I will fit a simple per-joint response model on training data (joint displacement per step as a function of the action and joint velocity, with separate offsets for free motion and for holding the cube) and apply it to target hold data; the offset is the load in action units. If the target hold offset is a consistent multiple of the training hold offset on joints 1, 3 and 5, that gives the mass ratio; no extra offset would refute the heavier-cube explanation and leave friction as the candidate.

```python
from numpy.linalg import lstsq

def phase_masks(O, R):
    # free: gripper far from cube (no contact); hold: cube lifted clear of table and inside the grip
    d = np.linalg.norm(O[..., 7:10], axis=-1)
    free = d > 0.06
    hold = (O[..., 2] > 0.835) & (d < 0.03)
    return free, hold

def build(O, A, mask, j):
    # predict q[t+1]-q[t] from a[t], qd[t]
    dq = O[:, 1:, 10 + j] - O[:, :-1, 10 + j]
    a = A[:, :-1, j]; v = O[:, :-1, 31 + j]
    m = mask[:, :-1] & mask[:, 1:]
    return dq[m], a[m], v[m]

freeT, holdT = phase_masks(To, Tr)
freeG, holdG = phase_masks(Go, Gr)
print('samples: train free', freeT.sum(), 'train hold', holdT.sum(), 'target free', freeG.sum(), 'target hold', holdG.sum())

print('\nPer joint: model dq = alpha*a + beta*v + gamma, fitted on TRAIN FREE motion (data model, not policy weights)')
print(' j | alpha    beta    gamma     | resid mean: train free | target free | train hold | target hold | load in action units train / target | ratio')
res = {}
for j in range(7):
    dq, a, v = build(To, Ta, freeT, j)
    X = np.stack([a, v, np.ones_like(a)], axis=1)
    coef, *_ = lstsq(X, dq, rcond=None)
    def resid(O, A, mask):
        dq, a, v = build(O, A, mask, j)
        return (dq - (coef[0]*a + coef[1]*v + coef[2])).mean(), len(dq)
    r_tf, _ = resid(To, Ta, freeT); r_gf, _ = resid(Go, Ga, freeG)
    r_th, _ = resid(To, Ta, holdT); r_gh, _ = resid(Go, Ga, holdG)
    lt, lg = r_th / coef[0], r_gh / coef[0]
    res[j] = (coef, lt, lg)
    print(f' {j} | {coef[0]:.5f} {coef[1]:.5f} {coef[2]:+.6f} | {r_tf:+.6f} | {r_gf:+.6f} | {r_th:+.6f} | {r_gh:+.6f} | {lt:+.4f} / {lg:+.4f} | {lg/lt if abs(lt)>1e-4 else float("nan"):.2f}')

# Simpler, model-free check: mean action and mean joint velocity in hold, all episodes pooled
print('\nmean action in hold  train :', Ta[holdT].mean(axis=0))
print('mean action in hold  target:', Ga[holdG].mean(axis=0))
print('mean joint vel hold  train :', To[holdT][:, 31:38].mean(axis=0))
print('mean joint vel hold  target:', Go[holdG][:, 31:38].mean(axis=0))
# net displacement rate in hold (rad per step)
def drift(O, mask):
    out = []
    for j in range(7):
        dq = O[:, 1:, 10 + j] - O[:, :-1, 10 + j]
        m = mask[:, :-1] & mask[:, 1:]
        out.append(dq[m].mean())
    return np.array(out)
print('mean dq/step in hold train :', drift(To, holdT))
print('mean dq/step in hold target:', drift(Go, holdG))
```