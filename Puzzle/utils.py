import math
from numba import njit


@njit
def rotate(point, angle, around, to_int=False):
    center_x, center_y = around
    pos_x, pos_y = point
    
    cos_val = math.cos(angle)
    sin_val = math.sin(angle)
    
    delta_x = pos_x - center_x
    delta_y = pos_y - center_y
    
    new_x = center_x + cos_val * delta_x - sin_val * delta_y
    new_y = center_y + sin_val * delta_x + cos_val * delta_y
    
    if to_int:
        return int(new_x), int(new_y)
    
    return new_x, new_y


@njit
def angle_between(v1, v2):
    angle_v1 = math.atan2(-v1[1], v1[0])
    angle_v2 = math.atan2(-v2[1], v2[0])
    
    return angle_v1 - angle_v2
