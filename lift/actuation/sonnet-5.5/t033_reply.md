HYPOTHESIS: the delay-induced instability of the policy's joint-level feedback is the main systematic fault, and reducing the output gain of the wrist and redundant joints (0, 2, 4, 5, 6) is the best-justified repair. In approach the policy hardly uses these joints (mean |a| 0.1–0.28 unclipped), so the reduction mostly cuts loop gain and spares the descent, which joints 1 and 3 carry at saturation.

Side-effect check: the policy does not align yaw in approach (yaw error stays about 21° until t = 80 and no joint tracks the initial yaw error), so cutting the wrist gains does not remove a learned alignment behaviour. Failures in training do correlate with large yaw error at grasp (33° vs 19.5°), which is a policy limitation common to both environments. Now I'll compare fundamentally different edits as real weight changes (using the edited network's own Jacobians in the loop model): the output-gain edit, acc-pathway removal or restoration, velocity-input scaling, and anticipation via W0.

```python
def W_with(edit_fn):
    W=copy.deepcopy(W_orig); edit_fn(W); return W
def e_rows(g):  
    def f(W):
        gg=np.ones(8); gg[:7]=g; W['W2']=W_orig['W2']*gg[:,None]; W['b2']=W_orig['b2']*gg
    return f
def e_acc_scale(s):
    def f(W): W['W0']=W_orig['W0'].copy(); W['W0'][:,38:45]*=s
    return f
def e_vel_scale(s):
    def f(W): W['W0']=W_orig['W0'].copy(); W['W0'][:,31:38]*=s
    return f
def e_anticipate(tau):
    # x_f' = x_f + tau * sum_j M[f,j] v_j / sd_f  for kinematic position-type features (approach map)
    def f(W):
        W0n=W_orig['W0'].copy(); b0n=W_orig['b0'].copy()
        for j in range(7):
            for r,fi in enumerate(pos_idx):
                if fi in range(0,3) or fi in range(3,7): continue          # cube pose: not extrapolated
                coef=tau*M_app[r,j]/sd[fi]
                W0n[:,31+j]+=W_orig['W0'][:,fi]*coef*sd[31+j]; b0n+=W_orig['W0'][:,fi]*coef*mu[31+j]
        W['W0']=W0n; W['b0']=b0n
    return f
alts={"orig":lambda W:None,
      "rows A (wrist/red x0.6)":e_rows([0.6,1,0.6,1,0.6,0.6,0.6]),
      "acc cols -> 0":e_acc_scale(0.0),
      "acc cols x2.4 (restore magnitude)":e_acc_scale(2.4),
      "vel cols x0.5":e_vel_scale(0.5),
      "anticipate tau=0.05 (q+tau*v)":e_anticipate(0.05),
      "anticipate tau=0.10 (q+tau*v)":e_anticipate(0.10)}
print("osc |eig| of target-env loop with edited-network jacobians; (kp25, kp35) for approach | grasp | hold")
for nm,fn in alts.items():
    W=W_with(fn)
    print(f"{nm:36s}",[ (loop_eig_W(W,ph,25),loop_eig_W(W,ph,35)) for ph in ("app","grasp","hold")])
```