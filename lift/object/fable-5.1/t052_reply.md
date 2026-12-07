HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.4–0.5 cm constant bias along the finger axis, because its lateral command weights the arm's own absolute displacement more than the cube's; removing the absolute-y pull makes the loop relative and leaves only the constant bias.

A perceived cube shift of +0.5 cm in y during hover would cut the lift command by ~40 % (vz 0.00081→0.00050 train, 0.00125→0.00086 target), i.e. lower the hover height by ~0.5 cm, so the constant-bias correction should not act while the cube is held; the recorded hover g2c_y has sd only 0.15 cm, so hover does not need any lateral correction. I will therefore implement the bias correction as a perceived cube shift (cube_y and g2c_y together) that scales with the perceived finger opening — full (+0.4 cm) with open fingers, zero at the hold opening — which is a linear coupling in W0 (finger columns × lateral-cube weights), and combine it with V1. The offline checks: the settle predictor should give a near-zero mean and slope with reduced spread on train and target late-descent states; hover vz/release should match the base; empty-closed recovery actions should change little.

```python
S_OPEN = 1.258; QD_HOLD = 0.0205; QD_OPEN = 0.04
def gated_cube_shift_y(Wd_in, delta, s_open=S_OPEN, qd_hold=QD_HOLD, qd_open=QD_OPEN, use_cube=True):
    """Perceived cube y (cube_y and g2c_y) shifted by delta * g, g = (qd' - qd_hold)/(qd_open - qd_hold),
    qd' = s_open*qd + (1-s_open)*qd_open = perceived half-opening (remap B), qd = (q56 - q57)/2. Linear in inputs."""
    W0n = Wd_in['W0'].copy(); b0n = Wd_in['b0'].copy()
    v = W0n[:,8]/sd[8] + (W0n[:,1]/sd[1] if use_cube else 0.0)     # d pre0 / d (perceived cube y shift)
    k = delta/(qd_open-qd_hold)
    # qd' = s_open*((sd56*x56+mu56) - (sd57*x57+mu57))/2 + (1-s_open)*qd_open
    W0n[:,56] += v*k*s_open*sd[56]/2
    W0n[:,57] -= v*k*s_open*sd[57]/2
    b0n += v*k*(s_open*(mu[56]-mu[57])/2 + (1-s_open)*qd_open - qd_hold)
    return with_edit(W0n, b0n)
# sanity: gate value on recorded states
def gate(O): 
    qdp = S_OPEN*(O[:,56]-O[:,57])/2 + (1-S_OPEN)*QD_OPEN; return (qdp-QD_HOLD)/(QD_OPEN-QD_HOLD)
print('gate: train descent %.2f, train hover %.2f, target hover %.2f, target descent %.2f' % (gate(Od).mean(), gate(O_hover_tr).mean(), gate(O_hover_tg).mean(), gate(Ol_tg).mean()))
L04 = gated_cube_shift_y(V1, 0.004); L05 = gated_cube_shift_y(V1, 0.005)
U04 = (lambda Wd: with_edit(*(lambda W0n,b0n: (W0n, b0n + (W0n[:,8]/sd[8]+W0n[:,1]/sd[1])*0.004))(Wd['W0'].copy(), Wd['b0'].copy())))(V1)  # ungated constant shift, for comparison
for Wd,lab in [(Wbase,'base A+B+D'),(V1,'V1'),(L04,'L04 = V1 + gated shift 0.4cm'),(L05,'L05 = V1 + gated 0.5cm'),(U04,'U04 = V1 + ungated 0.4cm')]:
    score_settle(Wd, lab)
print()
for Wd,lab in [(Wbase,'base'),(V1,'V1'),(L04,'L04'),(L05,'L05'),(U04,'U04')]:
    s=[]
    for env,Oh in [('tr',O_hover_tr),('tg',O_hover_tg)]:
        a2=act_w(Wd,Oh); s.append('%s hover vz %.5f rel %.2f' % (env, vz(a2).mean(), (a2[:,7]<0).mean()))
    Oe,_ = empty_closed_states(otg); ae=act_w(Wd,Oe); Oet,_=empty_closed_states(otr); aet=act_w(Wd,Oet)
    s.append('empty-closed a7<0: tg %.2f tr %.2f' % ((ae[:,7]<0).mean(), (aet[:,7]<0).mean()))
    print('%-5s' % lab, ' | '.join(s))
```