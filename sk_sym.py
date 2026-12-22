import sympy as sp
Y1,Y2,Y3,Y4,Y5,Y6,K=sp.symbols('Y1 Y2 Y3 Y4 Y5 Y6 K')
Va,Vp=sp.symbols('Va Vp'); Vin=1; Vo=K*Vp
eqs=[(Vin-Va)*Y1+(Vp-Va)*Y2+(Vo-Va)*Y4-Va*Y6, (Va-Vp)*Y2+(Vin-Vp)*Y5-Vp*Y3]
sol=sp.solve(eqs,[Va,Vp],dict=True)[0]
H=sp.together(sol[Vp]); n,d=sp.fraction(H)
print("N:",sp.factor(n)); print("D:",sp.factor(d))
