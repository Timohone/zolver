import numpy as np

from .Enums import TypeEdge, TypePiece, rotate_direction
from .utils import rotate


class PuzzlePiece:
    def __init__(self, edges, pixels):
        self.position = (0, 0)
        self.edges_ = edges
        self.pixels = pixels
        self.nBorders_ = self.count_borders()
        self.type = TypePiece(self.nBorders_)
        self.is_border = self.nBorders_ > 0

    def get_bbox(self):
        x_coords = [p[0] for p in self.pixels]
        y_coords = [p[1] for p in self.pixels]
        return int(min(x_coords)), int(min(y_coords)), int(max(x_coords)), int(max(y_coords))

    def rotate_bbox(self, angle, around):
        x_min, y_min, x_max, y_max = self.get_bbox()
        corners = [
            rotate((x, y), angle, around) 
            for x in [x_min, x_max] 
            for y in [y_min, y_max]
        ]
        rotated_x = [corner[0] for corner in corners]
        rotated_y = [corner[1] for corner in corners]
        return (
            int(min(rotated_x)),
            int(min(rotated_y)),
            int(max(rotated_x)),
            int(max(rotated_y)),
        )

    def get_center(self):
        x_min, y_min, x_max, y_max = self.get_bbox()
        return ((x_min + x_max) // 2, (y_min + y_max) // 2)

    def translate(self, dx, dy):
        self.pixels = {(x + dx, y + dy): color for (x, y), color in self.pixels.items()}

    def rotate(self, angle, around):
        self.pixels = {
            rotate((x, y), angle, around, to_int=True): color
            for (x, y), color in self.pixels.items()
        }

    def get_image(self):
        x_min, y_min, x_max, y_max = self.get_bbox()
        img_array = np.full((x_max - x_min + 1, y_max - y_min + 1, 3), -1)
        for (x, y), color in self.pixels.items():
            img_array[x - x_min, y - y_min] = color
        return img_array

    def count_borders(self):
        border_edges = [edge for edge in self.edges_ if edge.type == TypeEdge.BORDER]
        return len(border_edges)

    def rotate_edges(self, rotation):
        for edge in self.edges_:
            edge.direction = rotate_direction(edge.direction, rotation)

    def edge_in_direction(self, direction):
        for edge in self.edges_:
            if edge.direction == direction:
                return edge

    def is_border_aligned(self, other_piece):
        for edge in self.edges_:
            if edge.type == TypeEdge.BORDER:
                other_edge = other_piece.edge_in_direction(edge.direction)
                if other_edge and other_edge.type == TypeEdge.BORDER:
                    return True
        return False
