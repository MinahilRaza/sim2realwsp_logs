HYPOTHESIS: Stalls (fingertips landing on the cube top) depend on the signed lateral offset of the cube at descent, not only on the clearance. The regression in run 40 showed a systematic offset: y_cross has intercept ≈ +3.3 to +4.1 mm in both train and target, meaning the cube is on average 3–4 mm to +y of the grip site when the hand reaches cube-top height. That would eat most of the 5–7 mm clearance of a rotated, larger cube.

The y-gain approach is too entangled with the policy's own damping to verify offline: the open-loop estimate of 0.13 per step is 7× the realised 0.018. The y-offset idea can be tested directly from data. I will define a stall per episode as: the hand never gets within 2 cm of the cube centre height before step 150. I will then tabulate it against the signed y at crossing, yaw, x offset and cube size for all 120 recorded episodes. If stalls occur predominantly at positive y_cross, with failures asymmetric in sign, the fix is an exact input shift. If they are symmetric, the bias is harmless and I drop this idea.

```python
def episode_stats(O, A, tag):
    rows=[]
    for e in range(O.shape[0]):
        gz=O[e,:,9]; gy=O[e,:,8]; gx=O[e,:,7]
        # first time hand centre within 6cm above cube centre (descending): crossing
        cr = np.argmax(gz>-0.06) if (gz>-0.06).any() else -1
        # use first time |gz| < 0.06
        cr = np.argmax(np.abs(gz)<0.06)
        mn = np.abs(gz[:150]).min()
        q = O[e,0,3:7]; yaw = np.degrees(2*np.arctan2(q[2],q[3])); yaw = (yaw+45)%90-45
        rows.append(dict(env=tag, ep=e, cross=cr, y_cross=gy[cr], x_cross=gx[cr], yaw=yaw, min_gz150=mn, stall=int(mn>0.02),
                         zrest=O[e,0,2], succ=int(O[e,-1,2]>0.84)))
    return pd.DataFrame(rows)
dtr=episode_stats(Otr,Atr,'train'); dtg=episode_stats(Otg,Atg,'target')
D=pd.concat([dtr,dtg],ignore_index=True)
print(D.groupby('env')[['stall','succ']].mean())
print(D[D.stall==1].round(4).to_string())
for env in ('train','target'):
    d=D[D.env==env]
    print(env,'y_cross signed mean %.4f sd %.4f ; frac y_cross>0: %.2f ; stall rate | y_cross>0.008: %.2f (n=%d), | y_cross<-0.003: %.2f (n=%d), | in between: %.2f (n=%d)'%(
      d.y_cross.mean(), d.y_cross.std(), (d.y_cross>0).mean(),
      d[d.y_cross>0.008].stall.mean(), (d.y_cross>0.008).sum(), d[d.y_cross<-0.003].stall.mean(), (d.y_cross<-0.003).sum(),
      d[(d.y_cross>=-0.003)&(d.y_cross<=0.008)].stall.mean(), ((d.y_cross>=-0.003)&(d.y_cross<=0.008)).sum()))
print(D.sort_values('y_cross',ascending=False).head(12)[['env','ep','y_cross','x_cross','yaw','min_gz150','stall','succ']].round(4).to_string())
print(D.sort_values('y_cross').head(8)[['env','ep','y_cross','x_cross','yaw','min_gz150','stall','succ']].round(4).to_string())
```