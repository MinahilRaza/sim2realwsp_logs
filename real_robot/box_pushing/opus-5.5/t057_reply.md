HYPOTHESIS: Besides the ±0.15 velocity cap and the slower response, the target's arm-control stage adds a constant forward drift of ≈ +0.012 m/s to vx (and ≈ +0.006 rad/s to wz) relative to training. The policy cannot see this drift. At half speed it creeps the robot towards the box by about 10% of full speed (≈20% in training-equivalent terms), consistent with the forearm passing 4-8 cm closer to the box than in training and knocking it.

The regression locates the offset at the arm-control network's velocity output. vel_target is +0.015 m/s at zero command in the target versus +0.0035 in training. It passes unchanged to the SDK and shows up in measured velocity (+0.010 at zero command; intercept +0.014 vs +0.002 in training). So the extra forward drift is about +0.012 m/s. This is a command-path bias that can be compensated by an output-bias shift of the vx row, with a matching input-bias correction so the network's internal state stays identical. Before adopting it, I need to know whether the drift is a stable property and not tied to particular situations. I will compute the zero-command vx offset of vel_target (and of measured vx) per rollout, and split it by phase (near_box vs far, arm swung left vs right, robot turning vs not). I will do the same for training's walk_cmd_vel. If the target offset is consistently about +0.012-0.015 across rollouts and phases while training stays near +0.003, a constant compensation is justified. If it varies strongly with state, a constant bias shift would be wrong in some situations.

```python
rows=[]
for k,(p,c) in enumerate(zip(P,C)):
    u=c['cmd_vel[0]'].values; vt=c['wrapper_out.vel_target[0]'].values; me=c['lin_vel_b[0]'].values
    near=tg['phases'][k,:len(u),0]; sh0=arr(p,'obs',46)[:,9]; wz=c['cmd_vel[2]'].values
    m=np.abs(u)<0.02
    rows.append(dict(k=k, n=m.sum(), vt_off=np.mean(vt[m]).round(4), meas_off=np.mean(me[np.r_[np.zeros(7,bool),m[:-7]]]).round(4),
                     vt_off_near=np.mean(vt[m&near]).round(4) if (m&near).sum()>20 else np.nan, vt_off_far=np.mean(vt[m&~near]).round(4) if (m&~near).sum()>20 else np.nan,
                     vt_off_sh0pos=np.mean(vt[m&(sh0>0.2)]).round(4) if (m&(sh0>0.2)).sum()>20 else np.nan, vt_off_sh0neg=np.mean(vt[m&(sh0<-0.2)]).round(4) if (m&(sh0<-0.2)).sum()>20 else np.nan,
                     vt_off_turn=np.mean(vt[m&(np.abs(wz)>0.1)]).round(4) if (m&(np.abs(wz)>0.1)).sum()>20 else np.nan))
df=pd.DataFrame(rows); print(df.to_string()); print('median over rollouts:', df[['vt_off','meas_off','vt_off_near','vt_off_far','vt_off_sh0pos','vt_off_sh0neg','vt_off_turn']].median().round(4).to_dict())
# training per phase
U=flat(tr,'vel_command',100)[:,0]; WK=flat(tr,'walk_cmd_vel',100)[:,0]; WZ=flat(tr,'vel_command',100)[:,2]; SH0=Otr[:,9]
m=np.abs(U)<0.02
print('train walk offset: all %.4f near %.4f far %.4f sh0>0.2 %.4f sh0<-0.2 %.4f turning %.4f'%(WK[m].mean(), WK[m&Ntr].mean(), WK[m&~Ntr].mean(), WK[m&(SH0>0.2)].mean(), WK[m&(SH0<-0.2)].mean(), WK[m&(np.abs(WZ)>0.1)].mean()))
```