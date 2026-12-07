HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's posture-defined hold set point is lowered by the wider/asymmetric finger readings, the bigger cube hangs lower in the fingers, and the heavier payload adds steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube because the descent carries a lateral offset along the finger axis that the 8 cm opening no longer tolerates for a 4.9 cm rotated cube.

The phase report is encouraging: early/approach actions change by only ~0.04 on average (the gripper command stays negative = open on 99-100% of steps), the closing-phase descent is ~0.0002 m/step slower (≈0.2 cm higher grasp over the closing steps), and the lift/hover commands rise as intended (train hover 0.00009→0.00077, target 0.00035→0.00107) while the fraction of "open" gripper commands during holding rises only slightly (0.20→0.24 train, 0.27→0.30 target). Since robosuite's Panda gripper integrates only the sign of a7 (fingers close whenever a7>0; data confirm fully open fingers at a7≈−0.4), what matters is the sign pattern: I will check the grasp-onset timing (first step with a7>0 on the recorded trajectories) and the longest runs of consecutive "open" commands during holding for the candidate versus the original in both environments; unchanged onset timing and no long release runs would clear the candidate for saving.

```python
def onset_step(A): 
    idx = np.where(A[20:,7] > 0)[0]; return 20+idx[0] if len(idx) else None
def longest_neg_run(a7):
    best=cur=0
    for v in a7:
        cur = cur+1 if v<0 else 0; best=max(best,cur)
    return best
for name,o,idxs in [('train',otr,range(100)),('target',otg,range(20))]:
    d_on=[]; runs_o=[]; runs_c=[]
    for i in idxs:
        A1 = act(o[i]); A2 = act_w(cand, o[i])
        t1, t2 = onset_step(A1), onset_step(A2)
        if t1 is not None and t2 is not None: d_on.append(t2-t1)
        t = t1 if t1 is not None else 90
        runs_o.append(longest_neg_run(A1[t+40:,7])); runs_c.append(longest_neg_run(A2[t+40:,7]))
    d_on=np.array(d_on)
    print('%s: onset step change (cand-orig): mean %+.2f, min %d, max %d, frac earlier %.2f | longest release run in hover: orig mean %.1f max %d -> cand mean %.1f max %d' % (
        name, d_on.mean(), d_on.min(), d_on.max(), (d_on<0).mean(), np.mean(runs_o), max(runs_o), np.mean(runs_c), max(runs_c)))
# the recorded (actual) onset in data vs policy recomputed (sanity: act reproduces recorded actions?)
print('max |policy_act - recorded action| train:', np.abs(act(otr.reshape(-1,60)) - atr.reshape(-1,8)).max())
```