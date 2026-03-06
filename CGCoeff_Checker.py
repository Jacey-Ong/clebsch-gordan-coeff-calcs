import numpy as np
from sympy.physics.quantum.cg import CG
from sympy import S, Rational
from ClebschGordanCoefficients import ClebschGordanCoefficients as my_class

def generate_j_values(max_j):
    # include both integers and half-integers up to max_j
    values = []
    step = Rational(1,2)
    j = Rational(0,1)
    while j <= max_j:
        values.append(j)
        j += step
    return values

# e.g. if j1_max = 1/2, then put Rational(1,2)
j1_values = generate_j_values(Rational(1,1))
j2_values = generate_j_values(Rational(1,1))

# Replace this with your class call
def my_cg(j1, m1, j2, m2, J, M):
    cg_val = my_class(j1, m1, j2, m2, J, M, will_print=False).OutputCGValues()
    return cg_val

def sympy_cg(j1, m1, j2, m2, J, M):
    cg_ref = float(CG(S(j1), S(m1), S(j2), S(m2), S(J), S(M)).doit().evalf())
    return cg_ref

def allowed_J_values(j1, j2):
    Jmin = abs(j1 - j2)
    Jmax = j1 + j2
    # step in whole units
    return [Jmin + k for k in range(int(Jmax - Jmin) + 1)]

def allowed_m_values(j): # m runs from -j to +j in steps of 1 
    return [Rational(-int(2*j),1)/2 + k for k in range(int(2*j)+1)]

def validate(tol=1e-10):
    mismatches = []
    for j1 in j1_values:
        for j2 in j2_values:
            for J in allowed_J_values(j1,j2):
                if J < abs(j1-j2) or J > j1+j2: 
                    continue 
                for m1 in allowed_m_values(j1): 
                    for m2 in allowed_m_values(j2): 
                        M = m1 + m2
                        try:
                            val = my_cg(
                                float(j1.evalf()), float(m1.evalf()), 
                                float(j2.evalf()), float(m2.evalf()), 
                                float(J.evalf()), float(M.evalf())
                            )
                            ref = sympy_cg(j1, m1, j2, m2, J, M)
                            print(f"(j1 = {j1}, m1 = {m1}, j2 = {j2}, m2 = {m2}, J = {J}, M = {M}) \n calculated CG: {val} \n actual CG: {ref} \n")
                            if not np.isclose(val, ref, atol=tol):
                                mismatches.append(((j1,m1,j2,m2,J,M), val, ref))
                        except Exception as e:
                            print(f"Error at {(j1,m1,j2,m2,J,M)}: {e}")
    return mismatches

if __name__ == "__main__":
    mismatches = validate()
    if mismatches:
        print("Mismatches found:")
        for case, val, ref in mismatches:
            print(f"{case}: got {val}, expected {ref}")
    else:
        print("All coefficients match SymPy within tolerance!")
