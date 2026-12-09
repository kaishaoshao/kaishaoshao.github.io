addi a0, a0, 16
vsetvli t0, a0, e8, m1, ta, ma
msetmtype a0, a1
vtzero mt0
vtle8 a0, 0(a1)
vtmms.tvv mt0, v8, v10
vtmv.v.t v8, a0
