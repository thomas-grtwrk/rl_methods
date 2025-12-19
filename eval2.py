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

action_symbols = {(-1,0):"\u2191",
                      (1,0):"\u2193",
                      (0,-1):"\u2190",
                      (0,1):"\u2192"}

actions_transport_green = [(3,-2), # goto red
                           (4,0)]  # goto yellow

actions_transport_blue = [(3,1)] # goto red

convergence_threshold = 1e-8

def display_policy(policy):
    c = 1
    for state in policy:
        if c % 5 != 0:
            print(action_symbols[policy[state]],end="")
        else:
            print(action_symbols[policy[state]])
        c = c + 1

def generate_policy(states):
    
    policy = {}
    for state in states:
        action = random.choice(actions_common)
        policy.update({state:action})
        
    return policy
        
def execute_action(state, action):

    state_y, state_x = state
    
    # Execute action:
    (a_y, a_x) = action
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
        next_state = (next_state_y, next_state_x)
        reward = 0
    #code.interact(local=locals(),banner="ex")
    return next_state, reward


states = [(i, j) for i in range(n_y) for j in range(n_x)]
#policy = generate_policy(states)


def eval_policy(states, policy):
    value_function = np.zeros((n_y,n_x))
    for _ in range(0,5000):
    
        #print('Iteration ' + str(_))
        delta = np.zeros((n_y,n_x))
        new_value_function = np.zeros((n_y,n_x))
        
        for state in states:
            action = policy[state]
            next_state, reward = execute_action(state, action)
            v_value = reward + discount * value_function[next_state]
            new_value_function[state] = v_value
            delta[state] = np.abs(new_value_function[state] - value_function[state])
            #code.interact(local=dict(globals(), **locals()),banner="eval states")
        #code.interact(local=dict(globals(), **locals()),banner="eval")   
        value_function = new_value_function
        """
        if _<10:
            print(value_function)
        if (_%10) == 0:
            print(value_function)
        """
        if np.max(delta) < convergence_threshold:
            break
    #code.interact(local=dict(globals(), **locals()))
    return value_function

def improve_policy(states, policy, value_function):
    
    #code.interact(local=dict(globals(), **locals()),banner='start')
    #print('recieved_policy',policy)
    for state in states:
        policy_stable = True
        #next_state, reward = execute_action(state, policy)
        old_action = policy[state]
        v_values = []
        for action in actions_common:
            next_state, reward = execute_action(state,action)
            v_value = reward + discount * value_function[next_state]
            #code.interact(local=dict(globals(), **locals()))
            if v_value > value_function[state]:
                policy[state] = action
                #v_values.append(reward + discount * value_function[next_state])
        #v_value = np.max(v_values)
    #code.interact(local=dict(globals(), **locals()),banner='finish')
    #print("improved_policy",policy)
    return policy
        
def iterate_policy():
    policy_stable = True
    new_policy = generate_policy(states)
    #print("initial",new_policy)
    while policy_stable:
        current_value_function = eval_policy(states, new_policy)
        old_policy = new_policy.copy()
        #code.interact(local=dict(globals(), **locals()),banner="initial")
        new_policy = improve_policy(states, new_policy, current_value_function)
        #print('new',new_policy)
        #print('old',old_policy)
        #print(current_value_function)
        #code.interact(local=dict(globals(), **locals()))
        if new_policy == old_policy:
            policy_stable = False
            #print(new_policy)
    return current_value_function, new_policy


#value_function = eval_policy(states, policy)
cvf,np = iterate_policy()
print(cvf)
display_policy(np)