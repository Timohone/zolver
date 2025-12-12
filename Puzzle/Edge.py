import numpy as np

from .Enums import TypeEdge, Directions


class Edge:
    def __init__(
        self,
        shape,
        color,
        edge_type=TypeEdge.HOLE,
        connected=False,
        direction=Directions.N,
    ):
        self.shape = shape
        self.shape_backup = shape
        self.color = color
        self.type = edge_type
        self.connected = connected
        self.direction = direction

    def backup_shape(self):
        self.shape_backup = np.copy(self.shape)

    def restore_backup_shape(self):
        self.shape = self.shape_backup

    def is_compatible(self, other_edge):
        return (
            (self.type == TypeEdge.HOLE and other_edge.type == TypeEdge.HEAD)
            or (self.type == TypeEdge.HEAD and other_edge.type == TypeEdge.HOLE)
            or self.type == TypeEdge.UNDEFINED
            or other_edge.type == TypeEdge.UNDEFINED
        )
