#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Aug  2 11:25:32 2025

@author: thomas
"""

import numpy as np
np.set_printoptions(linewidth=1000, precision=3)

A = np.eye(25,25)

discount = .95
prob_move = .25
common = -1 * discount * prob_move
transport_50 = .95*.50

# set corners

A[0,1] , A[0,5] = (common,common)
A[0,0] = 1-(.5*discount) # double state
#A[4,3] , A[4,9] = (common, common)
A[20,15], A[20,21] = (common, common)
A[20,20] = 1-(.5*discount) # double state
A[24,19], A[24,23] = (common, common)
A[24,24] = 1-(.5*discount) # double state

# set top edge

for index in range(0,3,1):
    A[1+index,0+index], A[1+index,2+index], A[1+index,6+index] = (common,common,common)
# reset reward state
A[1,0] , A[1,2] , A[1,6] = (0,0,0)

A[2,2] = 1-(.25*discount) # double state
A[3,3] = 1-(.25*discount) # double state
A[5,5] = 1-(.25*discount) # double state
A[9,9] = 1-(.25*discount) # double state
A[10,10] = 1-(.25*discount) # double state
A[14,14] = 1-(.25*discount) # double state
A[15,15] = 1-(.25*discount) # double state
A[19,19] = 1-(.25*discount) # double state
A[21,21] = 1-(.25*discount) # double state
A[22,22] = 1-(.25*discount) # double state
A[23,23] = 1-(.25*discount) # double state

# set rows

for index in range(0,15,1):
    A[5+index,0+index], A[5+index,4+index] , A[5+index,6+index], A[5+index,10+index] = (common,common,common,common)
# reset sides  
A[5,4] , A[9,10] , A[10,9] , A[14,15] , A[15,14] , A[19,20] = (0,0,0,0,0,0)

# set bottom edge

for index in range(0,3,1):
    A[21+index,16+index], A[21+index,20+index], A[21+index,22+index] = (common,common,common)
    
# set transport

A[1,17] = -.95
A[4,17] , A[4,24] = (-1*transport_50,-1*transport_50)
     
b = np.zeros(25)

b[[0,20,24]] = -.25
b[1] = 5
b[4] = 2.5
b[[2,3,5,9,10,14,15,19,21,22,23]] = -.125
        
value_function = np.linalg.solve(A, b) 
grid = np.reshape(value_function, (5,5))
print(grid)