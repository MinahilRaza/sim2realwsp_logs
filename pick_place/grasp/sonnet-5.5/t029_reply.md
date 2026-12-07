HYPOTHESIS: The target gripper's fingers move ~2.5-3x slower. At lift onset the gap is ~0.063-0.066 m in both environments (seed 9: 0.066 train, 0.063 target). Training fingers close the last 1.5 cm in ~3-4 steps, before the slowly starting lift has moved the hand; target fingers need ~8 steps, by which time the hand has moved 2-5 cm up and sideways.

Run 28 rules out the population push as a clean fix. Lift onset reorganises the whole first hidden layer: 223 of 256 units change pre-activation by more than 1, median 4.2. Pushing pre-activations back gives a muddle (y motion of -3 to -5 mm/step) rather than the pre-lift pattern, so delaying the arm's switch is effectively a whole-layer override.

A cleaner lever is the gripper output itself: a7 is a separate output, and run 18 showed the arm depends only weakly on the gripper state. So editing how the policy commands the gripper (closing earlier or pre-shaping narrower before the bottom, opening earlier at release) changes the timing without disturbing the arm's learned motion. To predict such edits offline I need a data model of the target gripper. I'll fit how the target gap responds to the command sign, using recent command signs and the current gap, on free-finger steps. If a rate limiter of about ±0.0021 m/step per sign with a one-step lag explains most of the variance, I can replay recorded approaches with edited gripper commands and predict the gap at lift onset.

```python
o=obs_t; a=act_t; P=tg['phases']
gap=o[:,:,60]-o[:,:,61]; fm=free_mask(o,P)
dg=gap[:,1:]-gap[:,:-1]
rows=[]
for e_ in range(20):
    for t in range(3,498):
        if fm[e_,t] and 0.004<gap[e_,t]<0.077:
            rows.append([dg[e_,t], np.sign(a[e_,t,7]), np.sign(a[e_,t-1,7]), np.sign(a[e_,t-2,7]), dg[e_,t-1], gap[e_,t]])
R=np.array(rows)
for cols,lab in [([1],'s_t'),([1,2],'s_t,s_t-1'),([1,2,3],'s_t..t-2'),([1,2,4],'s_t,s_t-1,dg_prev'),([1,2,3,4],'s_t..t-2,dg_prev')]:
    m_=LinearRegression().fit(R[:,cols],R[:,0]); print(lab,'R2',round(m_.score(R[:,cols],R[:,0]),3),'coef',m_.coef_.round(5),'icpt',round(float(m_.intercept_),5))
# rate-limiter check: mean dgap given (s_t, s_t-1)
for s1 in [-1,1]:
    for s0 in [-1,1]:
        mm=(R[:,1]==s1)&(R[:,2]==s0); print(f's_t={s1:+d} s_t-1={s0:+d}: n={mm.sum()} mean dgap {R[mm,0].mean():+.5f} std {R[mm,0].std():.5f}')
```