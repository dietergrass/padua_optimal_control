# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 07:38:34 2026

@author: Dieter
"""

scale = 2.0                    # Global variable

def create_animation():

    scale = 3.0                # Local to create_animation

    def update():

        scale = 4.0            # Local to update

        print("Inside update:", scale)

    update()

    print("Inside create_animation:", scale)
    for ii in range(0,3):
        print("Iteration ",ii)
    
    print(f"Total iterations {ii}.")


create_animation()

print("Global:", scale)