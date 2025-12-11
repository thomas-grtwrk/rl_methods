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

def generate_policy(states):
    
    policy = {}
    for state in states:
        action = random.choice(actions_common)
        policy.update({state:action})
        
    return policy
        
def execute_action(state, policy):

    state_y, state_x = state
    
    # Execute action:
    (a_y, a_x) = policy[state]
    next_state_y, next_state_x = state_y + a_y, state_x + a_x

    if next_state_y < 0 or next_state_y >= n_y or next_state_x < 0 or next_state_x >= n_x:
        next_state = state
        reward = -.5
    elif state == blue_state:
        next_state = (3,1)
        reward = 5
    elif state == green_state:
        next_state = random.choice(actions_transport_green)
        reward = 2.5
    else:
        next_state = policy[state]
        reward = 0

    return next_state, reward


states = [(i, j) for i in range(n_y) for j in range(n_x)]
policy = generate_policy(states)


def eval_policy(states,policy):
    value_function = np.zeros((n_y,n_x))
    for _ in range(0,5000):
    
        #print('Iteration ' + str(_))
        delta = np.zeros((n_y,n_x))
        new_value_function = np.zeros((n_y,n_x))
        
        for state in states:
            
            next_state, reward = execute_action(state, policy)
            v_value = reward + discount * value_function[next_state]
            new_value_function[state] = v_value
            delta[state] = np.abs(new_value_function[state] - value_function[state])
            
        value_function = new_value_function
        # Check the convergence criterion:
        if np.max(delta) < convergence_threshold:
            break
    return value_function

def improve_policy(states, policy, value_function):
    
    for state in states:
        policy_stable = True
        old_action = policy[state]
        v_values = []
        for actions in state:
            next_state = actions
            v_values.append(reward + discount * value_function[next_state])
        v_value = np.max(v_values)
        
def iterate_policy():
    pass


value_function = eval_policy(states, policy)
print(value_function)