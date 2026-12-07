HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy closes the gripper on its plunge trigger regardless of the hand's height above the carton (rel z in the gripper frame), so on the shorter carton the fingers close around its top edge; vetoing the close until the lagged gripper-frame rel z is below 4.0 cm (contact then lands at ~3 cm, the depth of all 10 successful target grasps) makes the grasp depth follow the carton height.

Gripper-frame rel z is the right cue (it measures the carton centre along the finger axis and equals what the fingers see even when the gripper is tilted; successful target grasps had rel z ≤ 0.036 at contact, failures ≥ 0.047). I will now build fix A: h0 unit 170 → sharp comparator tanh(α(x_relz − x*)) with threshold 0.040 m, its old downstream mean moved into b1; h1 unit 137 → tanh(β(h0_170+1)) (0 when the hand is low, ≈1 when high), its old output mean moved into b2; W2[7,137] = −C. Offline checks before saving: (1) on all recorded observations, clipped actions of the edited policy differ from the original only in the gripper output, and only where rel z > 0.04 and the original wanted to close; (2) the hold/carry steps (rel z ≈ 0.03-0.05 in recorded data — those above 0.04 will be flagged, which I will inspect: in the edited closed loop the grasps happen deeper, but I need the recorded holds above 0.04 to understand the exposure); (3) on each target plunge, the step/height at which the edited policy would first command close.

```python
alpha, beta, C, thr = 60.0, 2.0, 6.0, 0.040
mean2, std2 = NORM['obs_mean'][2], np.sqrt(NORM['obs_var'][2]+NORM['epsilon'])
xstar = (thr - mean2)/std2
u0, v1 = 170, 137
def build_fixA(alpha, beta, C, thr):
    Wm = {k: load_original(k).copy() for k in NAMES}
    xs = (thr - mean2)/std2
    # remove old role of h0 unit u0 (keep its mean effect), make it the comparator
    m0 = h0[:,u0].mean(); Wm['b1'] = Wm['b1'] + Wm['W1'][:,u0]*m0; Wm['W1'][:,u0] = 0
    Wm['W0'][u0,:] = 0; Wm['W0'][u0,2] = alpha; Wm['b0'][u0] = -alpha*xs
    # remove old role of h1 unit v1 (keep its mean effect), make it the veto unit
    m1 = h1[:,v1].mean(); Wm['b2'] = Wm['b2'] + Wm['W2'][:,v1]*m1; Wm['W2'][:,v1] = 0
    Wm['W1'][v1,:] = 0; Wm['W1'][v1,u0] = beta; Wm['b1'][v1] = beta
    Wm['W2'][7,v1] = -C
    return Wm
WA = build_fixA(alpha, beta, C, thr)
# check 1: action differences over all recorded obs, by output and by phase
aA = policy_act(WA, Oall); dA = np.abs(aA - a_base)
print('max |delta| per output:', dA.max(0).round(3), ' mean:', dA.mean(0).round(4))
relz_all = Oall[:,2]
flip = (np.sign(aA[:,7]) != np.sign(a_base[:,7])) & (np.abs(aA[:,7]-a_base[:,7]) > 0.2)
print('grip sign flips: %d of %d samples; rel z at flips pct 1/10/50: %s' % (flip.sum(), len(Oall), np.percentile(relz_all[flip],[1,10,50]).round(3)))
print('flips where original closes (a7>0) and edited opens: %d; where original opens and edited closes: %d' % ((flip & (a_base[:,7]>0)).sum(), (flip & (a_base[:,7]<0)).sum()))
# joint-action differences
print('joint action max |delta| (all samples): %.3f, frac > 0.05: %.4f' % (dA[:,:7].max(), (dA[:,:7] > 0.05).mean()))
# check 2: recorded hold steps with rel z > thr (exposure)
hold_relz = []
for e in range(100):
    g = TR['phase_first_step'][e][1]
    if g<0: continue
    idx = np.where(TR['phases'][e][:,1] & ~TR['phases'][e][:,5])[0]; idx = idx[idx>g+6]
    hold_relz.append(TR['obs'][e][idx,2])
hold_relz = np.concatenate(hold_relz)
print('recorded training hold steps: frac rel z > thr: %.3f (these grasps would be made deeper by the edit, see check 3)' % (hold_relz > thr).mean())
# check 3: target plunges: first step after tc where edited policy commands close on recorded trajectory
print('target ep (seed): tc, first edited-close step, rel z there, hand height above carton top (world) there, success(orig)')
for e, tc in sorted(tc_tg.items()):
    o = TG['obs'][e]; aa = policy_act(WA, o[tc:tc+40]); 
    k = np.where(aa[:,7] > 0)[0]; k = k[0] if len(k) else -1
    t = tc + k
    print(f'  {e:2d} ({seeds[e]:2d}): tc={tc}, close@{t}, relz={o[t,2]:.3f}, eefz - top = {o[t,51]-o[t,9]-0.0624:+.3f}, orig succ={TG["success"][e]}')
```