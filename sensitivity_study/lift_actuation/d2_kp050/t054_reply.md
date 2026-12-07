HYPOTHESIS: The target plant's 2-step action delay (plus about 0.7× joint response) pushes the policy's arm loop into saturated 1.5–2.5 Hz ringing during the approach. The gripper then closes while the grip site is centimetres off target (too high or swung sideways), producing edge grasps that slip, low holds, or misses.

Run 53 shows the remaining two failures follow the same mechanism. In ep 4 arm actions are saturated (max|a| = 1.00) through the whole approach, and closing starts with the grip site 3.2 cm above the cube while the eef swings ±1 cm in xy. The fingers clamp on air, tilt the cube by up to 20°, and every retry fails. In ep 15 the eef swings about 2 cm sideways in x within 10 saturated steps while the fingers close. The cube is pinched at its edge (finger q 0.008 instead of about 0.02), lifted, tilts and falls. So all four failures (high grasp in ep 1 and 2, sideways swing in ep 15, premature close plus swing in ep 4) come from the ringing approach. Reducing arm output strength is the remedy the loop model supports, and clipping is the reason it is safe for speed: g only lowers gain in the linear region, while saturated reaching stays at full speed. To choose g by a principled criterion rather than tuning, I compute in the model the critical gain at which each loop (training/target plant, pre-grasp/hold) loses stability. I then set the target gain margin equal to the margin the policy had in training, g = g_c,target / g_c,train. I also check how often pre-clip arm outputs exceed 1 and 1/g, to see how much of the approach stays saturated.

```python
def rho_g(K,models,g):
    M,B,iv=build_M(K,models,g); return max(abs(np.linalg.eigvals(M)))
def crit_gain(K,models,lo=0.3,hi=4.0):
    # smallest g>lo where rho>=1 (scan coarse then bisect) -- model analysis, not weight search
    gs=np.linspace(lo,hi,75); r=[rho_g(K,models,g) for g in gs]
    idx=next((i for i,x in enumerate(r) if x>=1),None)
    if idx is None: return None
    a,b=gs[idx-1],gs[idx]
    for _ in range(30):
        m=(a+b)/2
        if rho_g(K,models,m)>=1: b=m
        else: a=m
    return (a+b)/2
for ph,K in [('pre',Kpre),('hold',Khold)]:
    ctr=crit_gain(K,mtr); ctg=crit_gain(K,mtg)
    print(f"{ph}: critical gain train {ctr:.3f}, target {ctg:.3f} -> margin-matching g = {ctg/ctr:.3f}")
# saturation statistics of pre-clip arm outputs
for name,D,idx in [('train',tr,range(100)),('target',tg,range(20))]:
    P=np.concatenate([np.abs(pre_out(W,D['obs'][e])[:,:7]) for e in idx])
    P2=np.concatenate([np.abs(pre_out(W,D['obs'][e][60:160])[:,:7]) for e in idx])
    print(f"{name}: all-steps frac|pre|>1 {np.mean(P>1):.3f}, >1.43 {np.mean(P>1.43):.3f}, >2 {np.mean(P>2):.3f} | approach t60-160: >1 {np.mean(P2>1):.3f}, >1.43 {np.mean(P2>1.43):.3f}")
```