vsetvli t0, a0, e8, m1, ta, ma
vle8.v v8, (a1)
vle8.v v10, (a2)
msetmtype a3, a4
vtzero mt0
vtle8 a0, 0(a1)
vtmms.tvv mt0, v8, v10
vtmv.v.t v12, a0
vadd.vv v12, v12, v8
vse8.v v12, (a5)
fadd.s fa0, fa1, fa2
fmul.s fa0, fa0, fa3
