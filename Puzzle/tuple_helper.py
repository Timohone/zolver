def add_tuple(a, b):
    return a[0] + b[0], a[1] + b[1]


def sub_tuple(a, b):
    return a[0] - b[0], a[1] - b[1]


def equals_tuple(a, b):
    return a[0] == b[0] and a[1] == b[1]


def is_neighbor(c1, c2, dir):
    for coord in dir:
        if equals_tuple(coord[0], c1):
            return False
    
    same_x = c1[0] == c2[0]
    same_y = c1[1] == c2[1]
    
    if same_x:
        return abs(c1[1] - c2[1]) == 1
    elif same_y:
        return abs(c1[0] - c2[0]) == 1
    
    return False


def corner_puzzle_alignment(c, corner_pos):
    for coord, pos in corner_pos:
        if coord[0] == c[0] or coord[1] == c[1]:
            return True
    return False


def display_dim(dims):
    return [(x + 1, y + 1) for x, y in dims]
