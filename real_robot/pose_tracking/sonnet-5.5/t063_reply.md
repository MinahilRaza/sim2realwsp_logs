HYPOTHESIS: The failure is a limit cycle from the policy's instantaneous velocity feedback meeting about 50 ms of extra arm lag; the smaller remaining misses are static aiming errors with the body frozen.

On 150 chained new goals the full candidate succeeds 150/150 in both surrogates, against 12 and 122 for the original, with no gross failures and no deeper body approaches. The slightly stronger aim pitch (0.03 per metre, about 1.7 degrees) matches the measured tip-high bias on random goals and on the recorded target goals. It also gives goals 0 and 3 more margin, including with friction, with library success unchanged, so I will use it with the 0.02 reach stretch. Before saving, the offline check on recorded observations, independent of any surrogate, is this. On the oscillating target steps the edited network should react far less to the 4 Hz motion. On settled steps its action should move the commanded fingertip down (and slightly forward for far goals), and the velocity columns should leave resting actions untouched.

```python
FINAL = build_final(vel=0.5, gerr=1.3, k=0.03, kx=0.02, lp=True)
Dyn = Dw
def act_of(W, X): return np.clip(fwd(W32(W), X.astype(np.float32)), -3, 3).astype(float)
def tip_of_action(a, qfix=None):
    q = CENTER + np.clip(a[:,:6],-1,1)*HALF
    return fk_batch(np.c_[q, np.zeros(len(q))])
# check 1: ripple on recorded oscillating target observations
for lab,W in [('original',W0orig),('dynamics part only',Dyn),('final',FINAL)]:
    r=[]; tipr=[]
    for i in [1,2,3,5,6,7,9,10,11,13,14,15,17,18,19]:
        X=tg['obs'][i,:tg['length'][i]]; a=act_of(W,X)
        r.append(((a-smooth(a))[60:-8]**2).mean(0)); tp=tip_of_action(a); tipr.append((((tp-smooth(tp))[60:-8])**2).sum(1).mean())
    print(f"check1 {lab:20s} 4 Hz action ripple rms sh0..wr1", np.round(np.sqrt(np.mean(r,0))[:6],3), ' commanded-tip ripple rms (m)', np.round(np.sqrt(np.mean(tipr)),4))
# check 2: velocity part leaves exactly-resting inputs unchanged
vel_cols = cols_of('qd')+cols_of('tipv')
Wv = edit_vel(0.5,0.5,edit_vel_lowpass())
X = np.concatenate([tr['obs'][i,350:400] for i in range(100) if tr['length'][i]>=400]).astype(float)
Xr = X.copy(); Xr[:,vel_cols]=0
print('check2 max |action change| from velocity edit when velocity inputs are zero:', np.abs(act_of(Wv,Xr)-act_of(W0orig,Xr)).max())
# check 3: settled steps, direction of the change in commanded tip
for lab, sel_X, sel_g in [('train settled (library goals)', X, None),
                          ('target late (4 goals)', np.concatenate([tg['obs'][i,tg['length'][i]-100:tg['length'][i]] for i in range(20)]).astype(float), None)]:
    Xs = sel_X.copy(); Xs[:,vel_cols]=0
    d = tip_of_action(act_of(FINAL,Xs)) - tip_of_action(act_of(W0orig,Xs))
    gx = Xs[:,OBS_FIELDS['hist5_target_b']][:,0]
    for lo,hi in [(-1,0.6),(0.6,0.9),(0.9,2)]:
        m=(gx>=lo)&(gx<hi)
        if m.sum(): print(f"check3 {lab}: goal x in [{lo},{hi}) n={m.sum()} commanded tip shift mean xyz {np.round(d[m].mean(0),4)}  frac z down {(d[m,2]<0).mean():.2f}")
# check 4: during the approach in recorded training rollouts (large velocities), size and direction of change
Xa = np.concatenate([tr['obs'][i,2:40] for i in range(100) if tr['length'][i]>=40]).astype(float)
ao, an = act_of(W0orig,Xa), act_of(FINAL,Xa)
q_now = Xa[:,OBS_FIELDS['hist5_arm_q_rel']][:,:6]+DEF7[:6]
uo = CENTER+np.clip(ao[:,:6],-1,1)*HALF - q_now; un = CENTER+np.clip(an[:,:6],-1,1)*HALF - q_now
cos = (uo*un).sum(1)/(np.linalg.norm(uo,axis=1)*np.linalg.norm(un,axis=1)+1e-9)
print('check4 approach steps: cosine(commanded joint motion orig, final) median %.3f p5 %.3f ; size ratio median %.3f; rms action change'%(np.median(cos), np.percentile(cos,5), np.median(np.linalg.norm(un,axis=1)/np.linalg.norm(uo,axis=1))), np.round(np.sqrt(((an-ao)**2).mean(0))[:6],3))
```