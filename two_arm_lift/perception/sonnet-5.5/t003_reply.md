HYPOTHESIS: the pot's initial position, or its geometry, differs in the target environment. At step 0 pot_pos and the handle positions differ by up to 1.6 cm for matched seeds, while the robot state is identical.

At step 0 only the pot-related fields differ (up to 1.6 cm), and pot_quat is identical. That points to a change in the pot itself: a size or height change, an offset, or a different mass that makes it settle differently. Robot initial states match exactly. I will break the step-0 difference down by axis (x, y, z) for each seed, and also check the handle separation and the handle positions relative to the pot centre. If the z component is constant, the pot is taller or shorter, or the table height changed. If the handle-to-centre distance differs, the pot is scaled. If x and y shift by a constant, the pot was moved.

```python
P = OBS_FIELDS
def f(O, name): return O[..., P[name]]
for k,s in enumerate(seeds):
    a = O_tr[s,0]; b = O_tg[k,0]
    dp = f(b,'pot_pos')-f(a,'pot_pos'); dh0=f(b,'handle0_xpos')-f(a,'handle0_xpos'); dh1=f(b,'handle1_xpos')-f(a,'handle1_xpos')
    sep_a = np.linalg.norm(f(a,'handle1_xpos')-f(a,'handle0_xpos')); sep_b=np.linalg.norm(f(b,'handle1_xpos')-f(b,'handle0_xpos'))
    print(s, np.round(dp,4), np.round(dh0,4), np.round(dh1,4), 'sep', round(sep_a,4), round(sep_b,4), 'potz tr/tg', round(a[2],4), round(b[2],4))
# training pot z distribution
print('train pot z step0', np.round(np.percentile(O_tr[:,0,2],[0,50,100]),4))
print('train pot z over time median', np.round(np.median(O_tr[:,:,2]),4))
```