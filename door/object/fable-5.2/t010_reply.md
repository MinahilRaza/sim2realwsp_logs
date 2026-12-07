HYPOTHESIS: The target lever handle is physically smaller than the training one (at least shorter at its free end), so the hand, which the policy places near the lever tip, catches less of it or misses it and slips off during the turn.

Run 9 validates my hand model on training data: in 100 training episodes no palm or finger sample point enters the nominal lever volume before first contact. In target, the palm (episodes 2, 8, 9, 13, 14) and a finger (episodes 0, 5, 7, 9) pass through the nominal lever near its free end (x from 0.004 to 0.022 m relative to the handle site; the nominal tip is at 0.025) without moving the handle. So at least the last 2 cm of the lever is missing in target. First contact is also later in target (mean step 49 against 36). To measure how much is missing and whether the thickness also changed, I will compute the gap between the hand model and the nominal lever at the moment of first contact in each environment: about zero is expected in training, and in target the location of the true first touch (which x, y, z on the lever) tells me where the real surface is.

```python
def box_dist(P, lo, hi):
    # signed-ish distance from points to axis-aligned box: positive outside, negative = penetration depth inside
    c = (lo + hi) / 2; h = (hi - lo) / 2
    d = np.abs(P - c) - h
    outside = np.linalg.norm(np.maximum(d, 0), axis=-1)
    inside = np.minimum(d.max(axis=-1), 0)
    return outside + inside

LEV_LO = np.array([-0.125, -0.015, -0.02]); LEV_HI = np.array([0.025, 0.015, 0.02])

def contact_report(D, i, t):
    H = hand_pts_handle_frame(D, i, np.array([t]))
    best = None
    for k in H:
        P = H[k][0]; dist = box_dist(P, LEV_LO, LEV_HI)
        j = np.argmin(dist)
        if best is None or dist[j] < best[1]: best = (k, dist[j], P[j])
    return best

rows = []
for nm, D, n in (('train', TR, 100), ('target', TG, 20)):
    for i in range(n):
        tc = first_contact(D, i)
        k, dist, p = contact_report(D, i, tc - 1)
        k2, dist2, p2 = contact_report(D, i, tc)
        loc = eef_local(D, i)
        rows.append(dict(env=nm, ep=i, tc=tc, part=k, gap_before=dist, gap_at=dist2, px=p2[0], py=p2[1], pz=p2[2],
                         ex=loc[tc, 0], ey=loc[tc, 1], ez=loc[tc, 2], dq=D['obs'][i, tc, 13] - D['obs'][i, tc - 1, 13]))
df = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(df[df.env == 'train'].describe().loc[['mean', 'std', 'min', '50%', 'max']].round(4))
print(df[df.env == 'target'].round(4).to_string(index=False))
print('\ntrain part counts', df[df.env == 'train'].part.value_counts().to_dict())
print('train gap_at quantiles', df[df.env == 'train'].gap_at.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(4).to_dict())
print('target gap_at quantiles', df[df.env == 'target'].gap_at.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(4).to_dict())
```