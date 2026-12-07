HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy's alignment-triggered plunge lowers the hand only ~1-2 cm while the fingers close (plunge speed ≈ −5 mm/step from j2 +1, j4 ≈ +0.5, j6 −1), so with the 2 cm lower carton top the fingers close around the edge; a stronger vertical drive during the plunge (e.g. j4 negative) would make the fingers close 2-4 cm deeper and restore a secure grasp.

Training grasps typically end with the grip site 4.5-6.6 cm above the centre (2-4 cm below the top), the hand dropping only ~1.3 cm (median) between the close command and the grasp; the plunge speed therefore limits how far below the top the fingers land, and cases where the hand went deeper (rel 0.02-0.03) still succeeded, so a deeper plunge is safe for the tall carton too. The candidate lever is the j4 output (pre-clip +3-5 in approach, +0.3-1.6 in the plunge, ≤ −0.5 in lift/carry): a negative bias of ~1.5 would flip j4 to −1 only during the plunge (and parts of place). Before pursuing this, I compute the full position Jacobian columns of j2, j4, j6 at the grasp configurations to quantify the horizontal side effects of driving j4 negative, and I tabulate the pre-clip j4 output by phase across all training episodes to see exactly where such a bias would bite.

```python
Jcols = []
for r in rec_tr:
    e, tc = int(r[0]), int(r[1]); q = TR['obs'][e, tc, 14:21]; Jcols.append(jac(q))
Jm = np.mean(Jcols, axis=0); Js = np.std(Jcols, axis=0)
print('mean position Jacobian at close configs (rows x,y,z; cols j1..j7):'); print(Jm.round(3)); print('std:'); print(Js.round(3))
print('per-step hand displacement for a=+1 on a joint (0.0088 rad/step): j2', (0.0088*Jm[:,1]*1000).round(1), 'mm; j4', (0.0088*Jm[:,3]*1000).round(1), 'j6', (0.0088*Jm[:,5]*1000).round(1))
# pre-clip j4 output by phase across training episodes
ph = TR['phases']; 
def phase_label(D, e, t):
    p = D['phases'][e,t]; pf = D['phase_first_step'][e]
    if p[5]: return 'done'
    if p[4]: return 'place'
    if p[3]: return 'carry'
    if p[2]: return 'lift'
    if p[1]: return 'grasp'
    return 'pre'
import collections
acc = collections.defaultdict(list)
for e in range(0,100,2):
    o = TR['obs'][e]; _,_,_,_,_,out_e = policy_forward(W, o)
    tc = [int(r[1]) for r in rec_tr if int(r[0])==e]
    for t in range(0,500,3):
        lab = phase_label(TR,e,t)
        if lab=='pre' and tc and t >= tc[0]: lab = 'plunge'
        if lab=='pre' and t < 15: lab = 'start'
        acc[lab].append(out_e[t])
for lab in ['start','pre','plunge','grasp','lift','carry','place','done']:
    v = np.array(acc[lab]); 
    print(f'{lab:7s} n={len(v):5d}  j4 pre pct 10/50/90: {np.percentile(v[:,3],[10,50,90]).round(2)}   j2: {np.percentile(v[:,1],[10,50,90]).round(2)}  j6: {np.percentile(v[:,5],[10,50,90]).round(2)}  grip: {np.percentile(v[:,7],[10,50,90]).round(2)}')
```