#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Aug  2 16:56:54 2025

@author: thomas
"""

import numpy as np
import random
import code

np.set_printoptions(linewidth=1000, precision=3, suppress=True)

discount = .95
n_x = 5
n_y = 5

grid = np.zeros((n_x,n_y))

blue_state = (0,1)
green_state = (0,4)
red_state = (3,2)
yellow_state = (4,4)

blue_reward = 5
green_reward = 2.5
off_grid_reward = -.5

actions_common = [(-1, 0),  # go up
           (1, 0),   # go down
           (0, -1),  # go left
           (0, 1)]   # go right

actions_transport_green = [(3,-2), # goto red
                           (4,0)]  # goto yellow

actions_transport_blue = [(3,1)] # goto red

convergence_threshold = 1e-8

def execute_action(state, action):

    state_y, state_x = state
    
    # Execute action:
    (a_y, a_x) = action
    next_state_y, next_state_x = state_y + a_y, state_x + a_x

   
    if next_state_y < 0 or next_state_y >= n_y or next_state_x < 0 or next_state_x >= n_x:
        next_state = state
        reward = -.5
    elif state == blue_state:
        next_state = (next_state_y, next_state_x)
        reward = 5
    elif state == green_state:
        next_state = (next_state_y, next_state_x)
        reward = 2.5
    else:
        next_state = (next_state_y, next_state_x)
        reward = 0

    return next_state, reward


states = [(i, j) for i in range(n_y) for j in range(n_x)]

value_function = np.zeros((n_y,n_x))

for sweep in range(0,5000):

    #print('Iteration ' + str(sweep))
    delta = np.zeros((n_y,n_x))
    new_value_function = np.zeros((n_y,n_x))
    
    for state in states:
        
        v_values = []

        # set up state actions
        if state == blue_state:
            actions = actions_transport_blue
        elif state == green_state:
            actions = actions_transport_green
        else:
            actions = actions_common
        
        # loop over possible actions
        for action in actions:
            next_state, reward = execute_action(state, action)
            if state == blue_state:
                v_values.append(1 * (reward + discount * value_function[next_state]))
                #code.interact(local=locals(),banner="blue")
            elif state == green_state:
                v_values.append(.5 * (reward + discount * value_function[next_state]))
            else:
                v_values.append(.25 * (reward + discount * value_function[next_state]))
            new_value_function[state] = np.sum(v_values)
        
        # Measure the uncertainty in the value function estimate:
        delta[state] = np.abs(new_value_function[state] - value_function[state])
        
    value_function = new_value_function
    
    # Check the convergence criterion:
    if np.max(delta) < convergence_threshold:
        break
    
print(value_function)