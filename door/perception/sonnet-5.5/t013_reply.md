HYPOTHESIS: The target's handle_pos sensor reads the true position plus a constant world-frame bias of +0.01 m in x plus 2.8 mm white noise. The policy therefore acts as if the handle were 1 cm farther in x, and subtracting the bias in the layer-0 bias vector restores the intended behavior.

The edit changes actions mainly in the approach and turning phases (joint 3 by about −0.22, gripper by +0.17, joint 6 by +0.08). That is where the sensed handle-to-eef offset drives the behavior, and the pulling phase changes less. In the stalled states of failing episodes 5, 7 and 19, the edited gripper and joint-3 actions move toward the intended actions from the clean reconstruction. In episode 5, joint 3 goes from 0.38 to 0.15 against an intended 0.14. In episode 19, the gripper goes from 0.12 to 0.31 against an intended 0.39. Remaining checks are robustness: whether the fix holds across all 100 training initial states and all 20 target episodes, not just a few, and whether the error is uniform rather than driven by outliers. I'll also report the clean-train regression as a number, since the training environment's result is reported but not required.

```python
rng = np.random.default_rng(7)
def per_ep_err(Wc, O_eps, noise_seeds=3, bias=BX, sig=0.0028):
    out=[]
    for e in range(O_eps.shape[0]):
        Oe = O_eps[e,::2]; ai = policy_act(W_orig, Oe); errs=[]
        for s in range(noise_seeds):
            n = np.random.default_rng(1000*e+s).normal(0,sig,(len(Oe),3))+np.array([bias,0,0])
            Oc_ = Oe.copy(); Oc_[:,idx_hp]+=n; Oc_[:,idx_h2e]+=n
            errs.append(((policy_act(Wc,Oc_)-ai)**2).mean(0))
        out.append(np.sqrt(np.mean(errs,0)))
    return np.array(out)
E_o = per_ep_err(W_orig, tr['obs']); E_b = per_ep_err(W_B, tr['obs'])
print('100 train initial states, per-episode rms action err on corrupted obs (joint3, gripper):')
print(' original: mean', E_o[:,[3,7]].mean(0).round(3), 'p95', np.percentile(E_o[:,[3,7]],95,axis=0).round(3), 'max', E_o[:,[3,7]].max(0).round(3))
print(' edit B  : mean', E_b[:,[3,7]].mean(0).round(3), 'p95', np.percentile(E_b[:,[3,7]],95,axis=0).round(3), 'max', E_b[:,[3,7]].max(0).round(3))
print(' edit B worst-episode max over all 8 dims', E_b.max().round(3), ' orig', E_o.max().round(3))
print(' fraction of episodes where edit B reduces total err:', np.mean(E_b.sum(1)<E_o.sum(1)).round(2))
# per-episode pre-contact reconstruction on the 20 target eps
errs_o, errs_b = [], []
for e in range(20):
    pts = [t for (ee,t) in pre if ee==e]
    if len(pts)<3: continue
    Ot_e = O_tg[e,pts]; Oc_e = np.array([clean_target_obs(e,t) for t in pts]); ai = policy_act(W_orig,Oc_e)
    errs_o.append(np.sqrt(((policy_act(W_orig,Ot_e)-ai)**2).mean(0))); errs_b.append(np.sqrt(((policy_act(W_B,Ot_e)-ai)**2).mean(0)))
errs_o, errs_b = np.array(errs_o), np.array(errs_b)
print('target pre-contact per-episode (%d eps): orig mean/max total err %.3f/%.3f  edit B %.3f/%.3f'%(len(errs_o), errs_o.sum(1).mean(), errs_o.sum(1).max(), errs_b.sum(1).mean(), errs_b.sum(1).max()))
print(' episodes improved:', int((errs_b.sum(1)<errs_o.sum(1)).sum()), 'of', len(errs_o))
# input saturation check and bias sensitivity to the exact value: err if true bias were 0.0085 or 0.0115
Xn = normalize(Oall); print('max |normalised input| in target data (clip=10):', np.abs(Xn).max().round(2))
for bx_true in (0.0085, 0.0100, 0.0115):
    Ob = Ot.copy(); Oc2 = Oc.copy(); Ob[:,idx_hp] += (bx_true-0.0100)*np.array([1,0,0]); Ob[:,idx_h2e] += (bx_true-0.0100)*np.array([1,0,0])
    print(f' if true bias={bx_true}: edit B err vs intended', rms(policy_act(W_B,Ob)-a_o))
# regression on training environment (reported only): clean train obs
print('clean train obs, edit B vs orig action change by phase (rms joint3, gripper):')
hq_all = f(tr['obs'],'handle_qpos')[...,0].reshape(-1); hg_all=f(tr['obs'],'hinge_qpos')[...,0].reshape(-1)
Otr_f = tr['obs'].reshape(-1,64); da = policy_act(W_B,Otr_f)-policy_act(W_orig,Otr_f)
for k,m in {'approach':(np.abs(hq_all)<0.05)&(hg_all<0.02),'turning':(np.abs(hq_all)>=0.05)&(hg_all<0.02),'pulling':hg_all>=0.02}.items():
    print(' ',k, rms(da[m])[[3,7]])
```