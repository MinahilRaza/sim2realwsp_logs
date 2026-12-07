HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm white noise to the carton-position observation; the policy reads the carton mainly through the gripper-frame milk_to_eef_pos, so the hand descends ~2 cm off the true carton, knocks or pushes it, and the grasp fails or comes too late.

The averaged-Jacobian variant hardly helps (rms 2.0 vs 2.3 mm), while the LS diagnostic reveals *why* a linear function can do much better: R(q)^T b is exactly quadratic in the quaternion, and the unit-norm constraint lets the large-variance term y²+z² be rewritten as 1−x²−w², where x (≈0.97, small spread) linearises almost perfectly — so the x component carries the second-order information. I'll therefore derive the correction analytically: write g(q)=R(q)^T b in closed form, substitute y²+z²=1−x²−w² in g_x, and linearise each remaining monomial q_i q_j around the mean quaternion (q_i q_j ≈ q̄_i q_j + q̄_j q_i − q̄_i q̄_j). This is a pure derivation (no fitting); if its residual approaches the LS floor (≲1 mm rms, grasp-time tail of a few mm), I'll use it in place of the point-Taylor version.

```python
bx, by = b[0], b[1]
xb, yb, zb, wb = qbar  # expansion point (mean eef_quat over task steps), order x,y,z,w
# linearised monomials: return (coef vector over [x,y,z,w], const)
def mono(i, j):
    c = np.zeros(4); c[i] += qbar[j]; c[j] += qbar[i]; return c, -qbar[i]*qbar[j]
def lin_combo(terms):  # terms: list of (weight, (i,j)) plus constant
    c=np.zeros(4); k=0.0
    for wgt,(i,j) in terms:
        ci,ki = mono(i,j); c += wgt*ci; k += wgt*ki
    return c,k
X_,Y_,Z_,W_ = 0,1,2,3
# g_x = (2x^2 + 2w^2 - 1) bx + 2(xy + wz) by
cx,kx = lin_combo([(2*bx,(X_,X_)),(2*bx,(W_,W_)),(2*by,(X_,Y_)),(2*by,(W_,Z_))]); kx += -bx
# g_y = 2(xy - wz) bx + (1 - 2(x^2 + z^2)) by
cy,ky = lin_combo([(2*bx,(X_,Y_)),(-2*bx,(W_,Z_)),(-2*by,(X_,X_)),(-2*by,(Z_,Z_))]); ky += by
# g_z = 2(xz + wy) bx + 2(yz - wx) by
cz,kz = lin_combo([(2*bx,(X_,Z_)),(2*bx,(W_,Y_)),(2*by,(Y_,Z_)),(-2*by,(W_,X_))])
S = np.vstack([cx,cy,cz]); k_ = np.array([kx,ky,kz])
g_an = lambda q: q@S.T + k_
# verify closed-form g exactness first (quadratic formula vs scipy) on a sample
qq = Xq[:5]; 
def g_quad(q):
    x,y,z,w = q.T
    return np.stack([(1-2*(y**2+z**2))*bx + 2*(x*y+w*z)*by, 2*(x*y-w*z)*bx + (1-2*(x**2+z**2))*by, 2*(x*z+w*y)*bx + 2*(y*z-w*x)*by],-1)
print('closed-form check (should be ~0):', np.abs(g_quad(qq)-Yg[:5]).max())
res_an = Yg - g_an(Xq)
print('analytic constrained linearisation: mean abs', np.abs(res_an).mean(0), 'rms', np.sqrt((res_an**2).mean()))
r_An = pre10_res(g_an)
print('pre-grasp residual quantiles (mm): analytic', np.round(np.quantile(r_An,[0.5,0.9,0.95,1])*1000,1), ' | Taylor', np.round(np.quantile(r_T,[0.5,0.9,0.95,1])*1000,1), ' | LS floor', np.round(np.quantile(r_L,[0.5,0.9,0.95,1])*1000,1))
print('S (slopes)\n', S, '\nk', k_)
exg = G_tg.reshape(-1,3); print('target all-steps rms analytic', np.sqrt(((exg-g_an(Otg[...,52:56].reshape(-1,4)))**2).mean()))
```