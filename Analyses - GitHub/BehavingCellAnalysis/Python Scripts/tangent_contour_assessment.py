# Mortality Contour Analysis

# Connor McShaffrey; 2/28/2024

# Description: This code works with the 3D protocell model and uses multiprocessing to take a list of points that run tangent to
# a viability limit, and then numerically integrates them to see if they remain asymptotically viable. The points are then separated
# into two lists, one for the points that remain asymptotically viable and one for the points that do not. Note that this requires 
# exporting the data from the relevant part of the Mathematica notebook, and then importing the results back into the notebook. 
# Currently the Mathematica notebook is set up to just import the relevant data files without running this script, but this can easily be
# added in. 

#######################################################################################################################################

'Import Packages'

import numpy as np
from scipy.integrate import solve_ivp
import math as m

#######################################################################################################################################

'Import CSV Files'

contour1 = np.loadtxt(r"C:\Users\conno\Documents\upper_contour1_high.csv", delimiter=',')
contour2 = np.loadtxt(r"C:\Users\conno\Documents\upper_contour2_high.csv", delimiter=',')
contour3 = np.loadtxt(r"C:\Users\conno\Documents\M1_contour_high.csv", delimiter=',')
contour4 = np.loadtxt(r"C:\Users\conno\Documents\M2_contour_high.csv", delimiter=',')

#######################################################################################################################################

'Adding in Missing Values'

# The protocell is a 3D system but the contours were solved in 3D, so we need to add in the missing values for the third dimension.
# The full system is [M1,M2,X].

# For contour1 and contour 2, we have M1 and X, but not M2. For each point, M2=20-M1. We fill that in here to get contour1_3D and 
# contour2_3D.

contour1_3D = np.zeros((len(contour1),3))
contour2_3D = np.zeros((len(contour2),3))

for i in range(len(contour1)):
    contour1_3D[i,0] = contour1[i,0]
    contour1_3D[i,1] = 20 - contour1[i,0]
    contour1_3D[i,2] = contour1[i,1]

for i in range(len(contour2)):
    contour2_3D[i,0] = contour2[i,0]
    contour2_3D[i,1] = 20 - contour2[i,0]
    contour2_3D[i,2] = contour2[i,1]

# For contour3 we have M2 and X, but not M1. For each point, M1=0.1.

contour3_3D = np.zeros((len(contour3),3))

for i in range(len(contour3)):
    contour3_3D[i,0] = 0.1
    contour3_3D[i,1] = contour3[i,0]
    contour3_3D[i,2] = contour3[i,1]

# For contour4 we have M1 and X, but not M2. For each point, M2=0.1.

contour4_3D = np.zeros((len(contour4),3))

for i in range(len(contour4)):
    contour4_3D[i,0] = contour4[i,0]
    contour4_3D[i,1] = 0.1
    contour4_3D[i,2] = contour4[i,1]

#######################################################################################################################################

'Protocell ODE'

# For all of the contours, we need to numerically integrate the ODEs to see if the points remain asymptotically viable. We define the
# ODEs here. The conditions for asymptotic viability are that M1 and M2 does not fall beneath 0.1, and that their sum does not exceed
# 20. This will be defined as events.

def protocell_ODE(t, vec):

    # Normal Parameters
    gamma = 0.04
    kd = 0.05
    K1 = 4
    n = 3
    K2 = 0.5
    h = 20
    V = 2
    epsilon1 = 0.4
    epsilon2 = 0.22
    
    
    # ODE vector element
    M1 = vec[0]
    M2 = vec[1]
    X = vec[2]
    
    # Coupled Equations
    dM1dt = gamma * ((M2**n)/((K1**n) + (M2**n))) * 10/(0.2 + m.e**(-epsilon1*X - epsilon2)) - kd*M1
    dM2dt = gamma * ((M1**n)/((K1**n) + (M1**n))) * 10/(0.2 + m.e**(epsilon1*X - epsilon2)) - kd*M2
    dXdt = V*(K2**h/(K2**h + (((M1 - M2)/(M1 + M2 + 1e-12) + 1)/2)**h) - 0.5)
    
    #Returning Each
    return(dM1dt,dM2dt,dXdt)


#######################################################################################################################################

'Survival Analysis'

# We now define a function that takes in a list of points and numerically integrates them. If the points remain asymptotically viable,
# they are added to a list called "survivors". If they do not, they are added to a list called "casualties". The function returns both
# lists.

def survival_analysis(contour):
    
        survivors = []
        casualties = []

        t=np.linspace(0,2000,6000)

        for i in range(len(contour)):
            vec = contour[i]
            sol = solve_ivp(protocell_ODE, (t[0],t[-1]), vec, dense_output=False)
            # If for all of sol M1+M2 is never greater than 20 and M1 and M2 are never less than 0.1, then the point is asymptotically
            # viable and appended to the survivors list. Otherwise, it is appended to the casualties list.
            if np.all(sol.y[0,:] >= 0.1) and np.all(sol.y[1,:] >= 0.1) and np.all(sol.y[0,:] + sol.y[1,:] <= 20):
                survivors.append(vec)
            else:
                casualties.append(vec)
        
        return survivors, casualties

#######################################################################################################################################

'Asymptotically Viable Points for Each Contour'

# We now run the survival analysis function on each of the contours.

contour1_asymp, contour1_transient = survival_analysis(contour1_3D)
contour2_asymp, contour2_transient = survival_analysis(contour2_3D)
contour3_asymp, contour3_transient = survival_analysis(contour3_3D)
contour4_asymp, contour4_transient = survival_analysis(contour4_3D)

#######################################################################################################################################

'Saving as CSV Files'

# We now save the asymptotically viable points as CSV files.

np.savetxt(r"C:\Users\conno\Desktop\Viab_Decomp\contour1_high_asymp.csv", contour1_asymp, delimiter=',')
np.savetxt(r"C:\Users\conno\Desktop\Viab_Decomp\contour2_high_asymp.csv", contour2_asymp, delimiter=',')
np.savetxt(r"C:\Users\conno\Desktop\Viab_Decomp\contour3_high_asymp.csv", contour3_asymp, delimiter=',')
np.savetxt(r"C:\Users\conno\Desktop\Viab_Decomp\contour4_high_asymp.csv", contour4_asymp, delimiter=',')
np.savetxt(r"C:\Users\conno\Desktop\Viab_Decomp\contour1_high_transient.csv", contour1_transient, delimiter=',')
np.savetxt(r"C:\Users\conno\Desktop\Viab_Decomp\contour2_high_transient.csv", contour2_transient, delimiter=',')
np.savetxt(r"C:\Users\conno\Desktop\Viab_Decomp\contour3_high_transient.csv", contour3_transient, delimiter=',')
np.savetxt(r"C:\Users\conno\Desktop\Viab_Decomp\contour4_high_transient.csv", contour4_transient, delimiter=',')
