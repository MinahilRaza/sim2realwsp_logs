HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency. While the force-limited handle turns slowly, the free hand orientation runs ahead of it, and the policy, reading turning progress from hand orientation (direction Dq), switches to its pull phase before the latch.

In the decisive window around the original onset (t_on − 15 to t_on + 10), R1.0 keeps a1 at 0.87–1.00, where the original falls to 0.34. That is the intended fix.

It also shifts a4 (forearm rotation) to about −0.85, against −0.45 originally and −0.25 in successes. The quaternion inputs now read "on schedule" while the joint inputs still show the lead, and this inconsistency is the likely source.

That bias is probably benign. The policy's own feedback on joint 4 is very stiff (d a4/d q4 about −16 to −18 per rad), so a −0.4 action bias settles as a forearm offset of only about 0.03 rad. The joint-half variant gives more success-like a0/a4 but larger side effects elsewhere and depends on a placement-sensitive data model.

For robustness to "conditions varying somewhat", the remaining risk is the latency loop. The target fast mode already sits near the edge (90th percentile 0.98). Next I check the stability model under plausible plant variations: kp 20 instead of 25, 3-step delay instead of 2, and kp 35 with 2-step delay. I compare R1.0 alone, R1.0 with acceleration input halved, and R1.0 with velocity and acceleration halved. If acceleration halving keeps the 90th percentile below 1 where R1.0 alone crosses it, the add-on buys real robustness at a small cost (phase-mean shift at most 0.07). If both cross together, it is not worth adding.

```python
def eval_model_pl(Wd, ph, kp, kd, d, sub=3):
    S = ST[(ph,'tg')][::sub]
    r = np.array([closed_loop_eigs(Wd, o, ph, kp, kd, d) for o in S])
    return np.median(r[:,0]), np.percentile(r[:,0],90), (r[:,0]>1).mean()
plants = {'kp25 d2 (id)':(25,10.0,2), 'kp20 d2':(20,2*np.sqrt(20),2), 'kp25 d3':(25,10.0,3), 'kp35 d2':(35,2*np.sqrt(35),2), 'kp25 d1':(25,10.0,1)}
for name in ['R1.0','R1.0+acc.5','R1.0+vel.5acc.5']:
    Wd = VAR[name]; out=[]
    for pn,(kp,kd,d) in plants.items():
        a = eval_model_pl(Wd,'turn',kp,kd,d); b = eval_model_pl(Wd,'reach',kp,kd,d)
        out.append(f'{pn}: turn {a[0]:.2f}/{a[1]:.2f}({a[2]:.2f}) reach {b[0]:.2f}/{b[1]:.2f}({b[2]:.2f})')
    print(f'== {name}'); print('   ' + '\n   '.join(out))
```