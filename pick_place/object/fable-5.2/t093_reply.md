HYPOTHESIS: The target carton is shorter but, as the matched grasp half-gaps show, not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

Two corrections from this run. The carton's width is unchanged: the half-gap in a stable lifted grasp has a target-to-train ratio of 1.00 on matched seeds, while the height ratio is 0.77. So only the height shrank, and a finger-width threshold should be a fixed value, not scaled with size. Also, most of the "unreleased" C3 cases were still approaching slowly when the model horizon ended (seeds 3, 35, 39, 40); only seeds 2 and 8 truly lifted away, so the abort rate is nearer 10% than 30%. The palm-first problem stands, though.

I will now build the two-condition interlock and score it in the model against C3 and the original. It reuses h0 unit 229 for the depth reading and h0 unit 75, the least important by mean-ablation (rms effect 0.017), for a finger-width reading; h1 unit 190 fires only when the site is too shallow and the half-gap is below a safe width, and only then pushes the gripper output towards open. I will start each rollout at most 30 steps before the recorded first touch to keep the horizon short, and classify each approach by the depth at which the fingers first narrow to 33, 27 and 21 mm: too shallow (under 1.75 cm), good, palm first (over 3.3 cm), or never.

```python
def cand_D(d0=0.013, f_safe=0.035, kappa=250.0, kappa_f=500.0, a=2.0, c=10.0, u0=229, u2=75, u1=190):
    Wn = W_copy()
    # fold the mean activity of the three reused units into the downstream biases (mean ablation)
    Wn['b1'] = Wn['b1'] + Wn['W1'][:, u0]*m0[u0] + Wn['W1'][:, u2]*m0[u2]
    Wn['b2'] = Wn['b2'] + Wn['W2'][:, u1]*m1[u1]
    # h0[u0] = tanh(kappa*(eef_z - top_z + d0)),  top_z = Z_FLOOR + TOP_RATIO*(milk_z - Z_FLOOR):  +1 = grip site too shallow
    Wn['W0'][u0, :] = 0.0
    Wn['W0'][u0, 51] = kappa*stdv[51]; Wn['W0'][u0, 9] = -kappa*TOP_RATIO*stdv[9]
    Wn['b0'][u0] = kappa*(mean[51] - TOP_RATIO*mean[9] - Z_FLOOR*(1-TOP_RATIO) + d0)
    # h0[u2] = tanh(kappa_f*(f_safe - f)),  f = 0.5*(gripper_qpos[0] - gripper_qpos[1]) = finger half-gap:  +1 = fingers already narrow
    Wn['W0'][u2, :] = 0.0
    Wn['W0'][u2, 60] = -0.5*kappa_f*stdv[60]; Wn['W0'][u2, 61] = 0.5*kappa_f*stdv[61]
    Wn['b0'][u2] = kappa_f*(f_safe - 0.5*(mean[60]-mean[61]))
    # h1[u1] = tanh(a*(h0[u0] + h0[u2] - 1)):  ~+1 only if both conditions hold, ~-1 otherwise
    Wn['W1'][:, u0] = 0.0; Wn['W1'][:, u2] = 0.0; Wn['W1'][u1, :] = 0.0
    Wn['W1'][u1, u0] = a; Wn['W1'][u1, u2] = a; Wn['b1'][u1] = -a
    # gripper output gets -(c/2)*(1 + h1[u1]):  0 when the interlock is off, about -c when on
    Wn['W2'][:, u1] = 0.0; Wn['W2'][7, u1] = -0.5*c; Wn['b2'][7] = Wn['b2'][7] - 0.5*c
    return Wn
def eval_gate2(W, d, milk_z, name, back=30, T=110, fts=(33,27,21), verbose=True):
    eps=[e for e in range(d['obs'].shape[0]) if first_close_step(d,e) is not None and first_move(d,e)>20]
    t0s=np.array([max(first_close_step(d,e)-1, first_move(d,e)-back, 12) for e in eps])
    ro_=kin_rollout2(W,d,eps,t0s,T=T,milk_z=milk_z)
    ob=ro_['obs']; top=0.8+TOP_RATIO*(ob[:,:,9]-0.8); dep=(top-ob[:,:,51])*100; f=ob[:,:,60]*1000
    res=[]
    for i,e in enumerate(eps):
        row={'ep':e,'t0':t0s[i],'max_depth':dep[i].max(),'final_depth':dep[i,-1],'min_f':f[i].min()}
        for ft in fts:
            hit=np.where(f[i]<=ft)[0]
            row['k%d'%ft]=int(hit[0]) if len(hit) else np.nan; row['d%d'%ft]=dep[i,hit[0]] if len(hit) else np.nan
        # finger behaviour while still above the top: min half-gap while depth<0.5cm
        ab=dep[i]<0.5; row['min_f_above']=f[i][ab].min() if ab.any() else np.nan
        # dive speed between depth -1 and +1 cm (mm/step)
        k1=np.where(dep[i]>=-1)[0]; k2=np.where(dep[i]>=1)[0]
        row['dive_rate']=20.0/(k2[0]-k1[0]) if len(k1) and len(k2) and k2[0]>k1[0] else np.nan
        res.append(row)
    df_=pd.DataFrame(res)
    if verbose:
        s='%-26s n=%3d | min half-gap while above top+0.5cm: med %.1f p10 %.1f | dive rate -1..+1 cm: med %.1f mm/step (n=%d)'%(name,len(df_),df_.min_f_above.median(),df_.min_f_above.quantile(.1),df_.dive_rate.median(),df_.dive_rate.notna().sum())
        for ft in fts:
            dcol=df_['d%d'%ft]; n=len(df_)
            s+='\n      half-gap first <= %d mm: shallow(<1.75) %.2f | good(1.75-3.3) %.2f | palm-first(>3.3) %.2f | never %.2f || depth p10 %.2f med %.2f p90 %.2f'%(
                ft,(dcol<1.75).sum()/n,((dcol>=1.75)&(dcol<=3.3)).sum()/n,(dcol>3.3).sum()/n,dcol.isna().sum()/n,dcol.quantile(.1),dcol.median(),dcol.quantile(.9))
        print(s)
    return df_,ro_,dep
variants2={'orig':Worig,'C3 depth-only':Wc3,'D d0=.013 fs=35':cand_D(0.013,0.035),'D d0=.013 fs=37':cand_D(0.013,0.037),'D d0=.010 fs=35':cand_D(0.010,0.035),'D d0=.016 fs=35':cand_D(0.016,0.035)}
EV2={}
print('=== 20 recorded TARGET episodes ===')
for nm_v,Wv in variants2.items(): EV2[('tg',nm_v)]=eval_gate2(Wv,tg,None,nm_v)
print('=== 100 TRAIN initial states, carton shrunk to target height ===')
for nm_v,Wv in variants2.items(): EV2[('trs',nm_v)]=eval_gate2(Wv,tr,MZ_T,nm_v,back=18)
```