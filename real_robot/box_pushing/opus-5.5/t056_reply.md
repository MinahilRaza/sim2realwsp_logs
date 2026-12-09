HYPOTHESIS: The main cause is the target's ±0.15 velocity cap together with the real Spot's slower response. In addition, the target command path appears to add a small constant forward drift to vx (≈ +0.015 m/s: forward commands realised at 1.10×, backward at 0.90×, versus 0.97×/1.03× in training), which pulls the robot towards the box relative to the policy's plan. Under the half-speed regime of Fix A this drift is twice as large in relative terms.

At saturation, the per-axis gains are within about ±10% of 1 in both environments, except for this vx asymmetry. Forward 0.165 m/s and backward -0.135 m/s for ±0.15 commands is exactly a +0.015 m/s offset. It matches the intercept I found earlier at the wrapper stage (vel_smoothed = 0.968·cmd + 0.015 in the target, versus walk = 0.954·cmd + 0.003 in training). So the offset originates in the arm-control stage, which receives different state inputs on the real robot, not in Spot's own walking. To decide whether it is a genuine constant bias worth compensating, I will locate it by regressing each stage on cmd_vel in the target: arm-control output (vel_target), smoothed, SDK-sent and measured. I will use the unsaturated range, near-zero commands and all data, and report the intercepts for vx (and vy, wz for comparison). If a consistent +0.01-0.02 m/s vx intercept appears from vel_target onward, including near zero command, it is a real forward drift that the policy cannot see. It could then be compensated by a small output-bias shift (b3[0]). If the intercept only shows up at saturation, it is a gain asymmetry and not worth an edit.

```python
for i,nm in enumerate(['vx','vy','wz']):
    U=[];VT=[];VS=[];SV=[];ME=[]
    for c in C:
        u=c[f'cmd_vel[{i}]'].values
        U.append(u[:-25]); VT.append(c[f'wrapper_out.vel_target[{i}]'].values[:-25]); VS.append(c[f'wrapper_out.vel_smoothed[{i}]'].values[5:-20])
        SV.append(c[f'sdk_sent_vel[{i}]'].values[8:-17]); dd={0:7,1:19,2:8}[i]
        ME.append((c[f'lin_vel_b[{i}]'] if i<2 else c['ang_vel_b[2]']).values[dd:len(u)-25+dd])
    U=np.concatenate(U); VT=np.concatenate(VT); VS=np.concatenate(VS); SV=np.concatenate(SV); ME=np.concatenate(ME)
    out=[]
    for lab,m in [('|u|<0.01',np.abs(U)<0.01),('|u|<0.14',np.abs(U)<0.14),('all',np.ones_like(U,bool))]:
        r=[]
        for nmY,Yv in [('vel_target',VT),('smoothed',VS),('sdk',SV),('meas',ME)]:
            ok=m&~np.isnan(Yv)
            if lab=='|u|<0.01': r.append('%s %.4f'%(nmY, np.mean(Yv[ok])))
            else:
                pf=np.polyfit(U[ok],Yv[ok],1); r.append('%s %.3fu%+.4f'%(nmY,pf[0],pf[1]))
        out.append('%-9s n=%6d: '%(lab,m.sum())+' | '.join(r))
    print(nm); print('\n'.join(out))
# training intercepts
for i,nm in enumerate(['vx','vy','wz']):
    U=[];WK=[];ME=[]
    for k in range(100):
        n=int(tr['length'][k]); u=tr['vel_command'][k,:n,i]; U.append(u[:-5]); WK.append(tr['walk_cmd_vel'][k,2:n-3,i]); ME.append((tr['base_lin_vel_b'][k,4:n-1,i] if i<2 else tr['base_ang_vel_b'][k,4:n-1,2]))
    U=np.concatenate(U); WK=np.concatenate(WK); ME=np.concatenate(ME)
    m0=np.abs(U)<0.01; m1=np.abs(U)<0.29
    print('train',nm,'|u|<0.01 n=%d walk %.4f meas %.4f'%(m0.sum(), WK[m0].mean(), ME[m0].mean()), ' | |u|<0.29 walk %.3fu%+.4f  meas %.3fu%+.4f'%(*np.polyfit(U[m1],WK[m1],1), *np.polyfit(U[m1],ME[m1],1)))
```