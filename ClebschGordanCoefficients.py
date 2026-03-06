import numpy as np
from scipy.linalg import null_space
from scipy.special import comb
import time
import copy
from math import factorial

class ClebschGordanCoefficients:
    def __init__(self, j_A: float, m_A: float, j_B: float, m_B: float, J: float, M: float, will_print = True):
        self.j_A = j_A
        self.m_A = m_A
        self.j_B = j_B
        self.m_B = m_B
        self.J = J
        self.M = M
        self.will_print = will_print
        # self.OutputCGValues()
            
    def InvalidQuantumNumbers(self):
        qm_nums_list = [self.j_A, self.m_A, self.j_B, self.m_B, self.J, self.M]
        for n in qm_nums_list:
            if 2*n != np.round(2*n):
                raise ValueError("Spin quantum numbers should only be half-integers.")
            else:
                continue

        # Absolute value of j_i should be greater than or equal to m_i, a violation would raise an error
        if np.abs(self.m_A) > self.j_A or np.abs(self.m_B) > self.j_B:
            raise ValueError("j_A or j_B should be greater or equal to the absolute value of m_A or m_B, respectively.")

        # Total spin J ranges from |j_A - j_B| to j_A + j_B
        if self.J < np.abs(self.j_A - self.j_B) or self.J > (self.j_A + self.j_B):
            raise ValueError("Invalid total spin (J) number.")
        
        # Total magnetic spin M ranges from -(j_A + j_B) to (j_A + j_B)
        if self.M < -(self.j_A + self.j_B) or self.M > self.j_A + self.j_B:
            raise ValueError("Invalid total magnetic spin (M) number.")
        
        # m lowerings as well as J and M lowerings from j_A + j_B can only be integers, not even half-integers!
        m_A_lowering_count = self.j_A - self.m_A
        m_B_lowering_count = self.j_B - self.m_B

        if m_A_lowering_count != np.round(m_A_lowering_count) or m_B_lowering_count != np.round(m_B_lowering_count): 
            raise ValueError("m_A or m_B is not integer steps away from j_A or j_B, respectively")

        m_lowering_count = self.j_A + self.j_B - self.M
        j_lowering_count = self.j_A + self.j_B - self.J

        if m_lowering_count != np.round(m_lowering_count) or j_lowering_count != np.round(j_lowering_count): 
            raise ValueError("J and M are not integer steps away from j_A + j_B")
         
    def Vanishing_CGCoeffs(self):
        if self.M != self.m_A + self.m_B:
            if self.will_print:
                print('The Clebsch-Gordan coefficients vanish when M is not equal to m_A + m_B.')
            return 0
        else:
            pass

        if np.abs(self.J) < np.abs(self.M):
            if self.will_print:
                print('The Clebsch-Gordan coefficients vanish when |J| is less than |M|.')
            return 0
        else:
            pass

    def NthLoweringOperator(self, eigenvector: dict, n = 1):
        if n < 0:
            raise ValueError('n is the number of times the lowering operator is applied, and it should be a non-negative integer.')
        
        lowered_eigenvector = copy.deepcopy(eigenvector)
        C = lambda j, m: np.sqrt(j*(j+1)-m*(m-1))

        # if n = 0, this loop does nothing, which is expected, and just returns a new copy of the input spin eigenvector
        for _ in range(int(n)):
            j = lowered_eigenvector['j']
            m = lowered_eigenvector['m']
            lowered_eigenvector = {
                'j': j,
                'm': m - 1,
                'constant': C(j,m)*lowered_eigenvector['constant']
            }

        return lowered_eigenvector

    def NonZero_CGCoeffs(self):
        m_lowering_count = int(self.j_A + self.j_B - self.M)
        j_lowering_count = int(self.j_A + self.j_B - self.J)

        m_A_lowering_count = int(self.j_A - self.m_A)
        m_B_lowering_count = int(self.j_B - self.m_B)

        # initializing the eigenvectors
        # CG for the base case (from constants), maximal J and M, is set to 1, via the orthonormality of both product and coupled basis 
        # And also Condon-Shortley phase convention (CGs are real and positive)
        coupled_eigenvector = {'j': self.j_A + self.j_B, 'm': self.j_A + self.j_B, 'constant': 1.0} 
        A_eigenvector = {'j': self.j_A, 'm': self.j_A, 'constant': 1.0}
        B_eigenvector = {'j': self.j_B, 'm': self.j_B, 'constant': 1.0}

        """
        The idea is that the action of the lowering operators on the product basis is akin to that of Pascal's triangle, where
        "terminal terms" are where m_A and m_B have respectively the highest and lowest possible value for a given M (and vice versa), and they
        only inherit one coefficient from one action of the lowering operator. Meanwhile all the other terms in the product basis
        inherit two coefficients from two actions of the lowering operator (the lowering operator for A and the one for B). From explicit 
        calculations of the recursion relations for maximum J we actually obtain the binomial coefficients for each product eigenvector. 
        """

        if j_lowering_count == 0 and m_lowering_count == 0:
            CGValue = coupled_eigenvector['constant']
        
        # for maximal J, non-maximal M case, where the lowering operator is used repeatedly to obtain the constants
        elif j_lowering_count == 0 and m_lowering_count > 0:
            coupled_eigenvector = self.NthLoweringOperator(coupled_eigenvector, m_lowering_count)    
            coupled_constant = coupled_eigenvector['constant']

            if self.j_A - self.m_A == m_lowering_count:                
                A_eigenvector = self.NthLoweringOperator(A_eigenvector, m_lowering_count)
                product_constant = A_eigenvector['constant']
            
            elif self.j_B - self.m_B == m_lowering_count:
                B_eigenvector = self.NthLoweringOperator(B_eigenvector, m_lowering_count)
                product_constant = B_eigenvector['constant']
            
            else:                
                A_eigenvector = self.NthLoweringOperator(A_eigenvector, m_A_lowering_count)
                B_eigenvector = self.NthLoweringOperator(B_eigenvector, m_B_lowering_count)

                # binomial coefficient! because Pascal's triangle
                product_constant = comb(m_lowering_count, m_A_lowering_count, exact=True)*A_eigenvector['constant']*B_eigenvector['constant'] 
            
            CGValue = product_constant/coupled_constant
        
        # for the general non-maximal J, non-maximal M case, the most difficult and arduous case
        else:
            """
            The idea behind this is that in order to move from J (=J_max) to J-k and from M (=J_max) to M-n (while satisfying the constraint that |M-n| <= |J-k| because otherwise CGs vanish)
            one traverses through the array of coupled eigenvectors (m is the row while j is the column) in what I call a "build-a-triangle-slide traversal" through the diagonal terms (m = k) 
            as well through all the required non-diagonal terms where M-n <= m < M-k, where m and j are each *lowered one at a time alternately* until you reach the corresponding diagonal J-k eigenvector, 
            and use the lowering operator by how many times needed to reach the needed M-n values. We thus fill out a "triangle" in the coupled eigenvectors column, where we know all the CGs within that triangle. 

            For n steps in m-lowering, one can obtain a (1,n+1) array of CGs corresponding to that coupled eigenvector. To take the k-th step in the j-lowering (with the needed alternating m-lowering 
            as well), one needs to have already obtained k number of (1,n+1) arrays, and concatenating them one has a (k,n+1) arrays, where k = n for the (1, n+1) null space to be solvable, and this is guaranteed when
            building the triangle slide.
            """

            # Initialize a list of known coupled & product eigenvectors in the diagonal of the (m,j) CG array for tracking
            diag_couple_eigenvectors = [coupled_eigenvector]
            eigenvector = (A_eigenvector, B_eigenvector) # tuple of dictionaries represents the tensor product pairing of A and B eigenvectors
            diag_prod_eigenvectors = [[eigenvector]] # 1st (index 0) element is a list with one tuple, 2nd (index 1) is a list with two tuples & so on

            for k in range(1, int(j_lowering_count+1), 1):
                # initialize an empty array for CGs with k rows and k+1 columns, where k (=1,2,...)
                CG_array = np.empty(shape=(k,k+1))

                # l for subsetting the rows of the CG_array
                for l in range(k):
                    prod_eigenvectors = diag_prod_eigenvectors[l]

                    # The coupled_constant for the index l (=0,1,2...) row of the CG_array is just the l-th vector of diag_couple_eigenvectors, lowered by k - l times
                    lowered_couple = self.NthLoweringOperator(diag_couple_eigenvectors[l], k-l)

                    # initializing a list of tuples for all the possible A and B eigenvector lowerings given a k-lowering
                    A_tensor_B_lowerings = []

                    # n for subsetting the columns of the CG_array
                    for i in range(k+1):
                        # product_constant variable initialization
                        product_constant = 0
                        # for each CG_array entry, it iterates over all the tuples in v, supposedly 
                        for v in prod_eigenvectors:
                            
                            # A and B lowerings are determined by the difference between the input m values and the target m values
                            A_lowering = int(v[0]['m'] - (self.j_A - (k - i)))
                            B_lowering = int(v[1]['m'] - (self.j_B - i))

                            # Validity check to make sure that the A and B lowerings are both positive, otherwise the loop iteration skips to the next eigenvector
                            if A_lowering < 0 or B_lowering < 0:
                                continue
                            
                            lowered_A = self.NthLoweringOperator(v[0], A_lowering)
                            lowered_B = self.NthLoweringOperator(v[1], B_lowering)
                            
                            # Given a sequence of A and B lowering operators of length k - l, where there are A_lowering (or B_lowering) numbers of A (or B), how many unique permutations are there?
                            multiplicity = factorial(k - l)/(factorial(A_lowering)*factorial(B_lowering))
                            # This is based on the assumption that A and B lowering operators are COMMUTATIVE. This is not true for operators in general.
                            product_constant += multiplicity*lowered_A['constant']*lowered_B['constant']/v[0]['constant']

                        # Add the all possible tuples of A and B lowered product eigenvectors to the list, while making sure there's no duplicates for j and m values
                        lowered_A['constant'] = product_constant
                        lowered_B['constant'] = product_constant
                        new_eigenvector = (lowered_A, lowered_B)
                        A_tensor_B_lowerings.append(new_eigenvector)
                                
                        CG_array[l,i] = product_constant/lowered_couple['constant']
                
                """
                To find the diagonal CGs for |j-k, m-k>, one requires one solving for the (1,k+1) null space of a (k,k+1) array, as another way to enforce 
                the orthonormality of eigenvectors from |J_max, J_max - k> to |J_max - k + 1, J_max - k>. The index of the row represents the CGs from such different 
                coupled eigenvectors for different coupled j values, while the columns represent the m_B_lowering_count for each product eigenvector term. 
                Visually this looks like finding the line where k hyperplanes intersect in (k+1)-dimensional space, and finding where that line 
                intersects a unit (k+1)-sphere.
                """

                # the output of the null_space is automatically orthonormal so the sum of the squares is already one, so it's a unit sphere coordinate already!
                CG_array_J_minus_1 = np.transpose(null_space(CG_array))

                # Enforce Condon-Shortley phase convention where the constant of the product basis vector with the highest m_A (in this case the LAST ONE) is set to be positive
                # Since a straight line always intersects a sphere at two points, this is akin to choosing which of the two points you're going to pick
                if CG_array_J_minus_1[0,-1] < 0:
                    CG_array_J_minus_1 = -CG_array_J_minus_1

                # The previous list, A_tensor_B_lowerings, which initially corresponded to the |j,m-1>, will be now be changed to pertain to the list for |j-1,m-1> instead 
                # (they share the same list of product eigenvectors)
                for s, t in enumerate(A_tensor_B_lowerings):
                    t[0]['constant'] = CG_array_J_minus_1[0,s]
                    t[1]['constant'] = CG_array_J_minus_1[0,s]

                # Since the A_tensor_B_lowerings list of tuples now pertains to the diagonal coupled eigenvectors, it will be added to the list of list of tuples (diag_prod_eigenvectors)
                diag_prod_eigenvectors += [A_tensor_B_lowerings]

                # Reset the constant of the j-lowered coupled eigenvector to 1, and add it to the list of diagonal coupled eigenvectors
                lowered_couple['j'] -= 1
                lowered_couple['constant'] = 1.0
                diag_couple_eigenvectors += [lowered_couple]
                # print(diag_couple_eigenvectors)
            
            """
            After the CGs for the diagonal eigenvectors have already been determined, take the (j_lowering_count + 1)-th list of "eigenvector tuples" in the diag_prod_eigenvectors list
            by (m_lowering_count - j_lowering count) times. This can only be a positive integer, otherwise it would violate the |J| >= |M| constraint, where CGs are automatically zero.

            """

            final_couple_eigenvector = diag_couple_eigenvectors[int(j_lowering_count)]
            final_prod_eigenvector = diag_prod_eigenvectors[int(j_lowering_count)]

            m_lowering_net = m_lowering_count - j_lowering_count
            final_lowered_couple = self.NthLoweringOperator(final_couple_eigenvector, m_lowering_net)
            coupled_constant = final_lowered_couple['constant']

            # This only works of len(final_prod_eigenvector) == j_lowering_count + 1. Check that this would always hold true
            product_constant = 0
            for v in final_prod_eigenvector:
                A_lowering = int(v[0]['m'] - (self.m_A))
                B_lowering = int(v[1]['m'] - (self.m_B))

                if A_lowering < 0 or B_lowering < 0:
                    continue
                            
                lowered_A = self.NthLoweringOperator(v[0], A_lowering)
                lowered_B = self.NthLoweringOperator(v[1], B_lowering)

                # Given a sequence of A and B lowering operators of length m_lowering_net, where there are A_lowering (or B_lowering) numbers of A (or B), how many unique permutations are there?
                multiplicity = factorial(m_lowering_net)/(factorial(A_lowering)*factorial(B_lowering))
                # Also note that v[0] and v[1] constants were intended to refer to the v tuple as a whole, it's just that v[0] == v[1] by design. 
                # As a workaround, either the v[0] or v[1] constant must be divided to the product_constant result to ensure a constant isn't multiplied twice.
                product_constant += multiplicity*lowered_A['constant']*lowered_B['constant']/v[0]['constant']
            
            CGValue = product_constant/coupled_constant

        return CGValue
    
    def OutputCGValues(self):
        start = time.perf_counter()
        self.InvalidQuantumNumbers()
        CGValue = self.Vanishing_CGCoeffs()
        
        if CGValue == 0 and not None:
            if self.will_print:
                print(f"The Clebsch-Gordan coefficient for <j_A = {self.j_A}, j_B = {self.j_B}, m_A = {self.m_A}, m_B = {self.m_B} | j_A = {self.j_A}, j_B = {self.j_B}, J = {self.J}, M = {self.M}> is {CGValue}")
                end = time.perf_counter()
                print(f"{end - start} seconds")
     
            return CGValue
        else:
            CGValue = self.NonZero_CGCoeffs()
            if self.will_print:
                print(f"The Clebsch-Gordan coefficient for <j_A = {self.j_A}, j_B = {self.j_B}, m_A = {self.m_A}, m_B = {self.m_B} | j_A = {self.j_A}, j_B = {self.j_B}, J = {self.J}, M = {self.M}> is {CGValue}")
                end = time.perf_counter()
                print(f"{end - start} seconds")
                
            return CGValue
        

 

            





            



                

                






                

















            






            

            
        

                


            




    
                



        
        

    
    


            




        





        

