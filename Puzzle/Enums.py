from enum import Enum


class Directions(Enum):
    N = (0, 1)
    S = (0, -1)
    E = (1, 0)
    W = (-1, 0)


directions = [Directions.N, Directions.E, Directions.S, Directions.W]


def rotate_direction(direction, steps):
    idx = directions.index(direction)
    return directions[(idx + steps) % 4]


def step_direction(direction1, direction2):
    return (directions.index(direction1) - directions.index(direction2) + 4) % 4


def get_opposite_direction(direction):
    for other_dir in directions:
        if direction.value[0] == -other_dir.value[0] and direction.value[1] == -other_dir.value[1]:
            return other_dir


class TypeEdge(Enum):
    HOLE = 0
    HEAD = 1
    BORDER = 2
    UNDEFINED = 3


class TypePiece(Enum):
    CENTER = 0
    BORDER = 1
    ANGLE = 2


class Strategy(Enum):
    NAIVE = 0
    FILL = 1
    BORDER = 2
