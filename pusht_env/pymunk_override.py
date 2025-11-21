from typing import Sequence, Tuple

import pygame
import numpy as np
import pymunk
from pymunk.space_debug_draw_options import SpaceDebugColor
from pymunk.vec2d import Vec2d


positive_y_is_up: bool = False


class DrawOptions(pymunk.SpaceDebugDrawOptions):
    def __init__(self, surface: pygame.Surface) -> None:
        self.surface = surface
        super(DrawOptions, self).__init__()
        self.flags = pymunk.SpaceDebugDrawOptions.DRAW_SHAPES

    def draw_circle(
        self,
        pos: Vec2d,
        angle: float,
        radius: float,
        outline_color: SpaceDebugColor,
        fill_color: SpaceDebugColor,
    ) -> None:
        pygame_position = convert_to_pygame_coordinates(pos, self.surface)

        pygame.draw.circle(
            self.surface,
            fill_color.as_int(),
            pygame_position,
            round(radius),
            0
        )
        pygame.draw.circle(
            self.surface,
            lighten_color(fill_color).as_int(),
            pygame_position,
            round(radius - 4),
            0
        )

        circle_edge_position = pos + Vec2d(radius, 0).rotated(angle)
        edge_pygame_position = convert_to_pygame_coordinates(circle_edge_position, self.surface)

    def draw_segment(self, a: Vec2d, b: Vec2d, color: SpaceDebugColor) -> None:
        point_a = convert_to_pygame_coordinates(a, self.surface)
        point_b = convert_to_pygame_coordinates(b, self.surface)
        pygame.draw.aalines(self.surface, color.as_int(), False, [point_a, point_b])

    def draw_fat_segment(
        self,
        a: Tuple[float, float],
        b: Tuple[float, float],
        radius: float,
        outline_color: SpaceDebugColor,
        fill_color: SpaceDebugColor,
    ) -> None:
        point_a = convert_to_pygame_coordinates(a, self.surface)
        point_b = convert_to_pygame_coordinates(b, self.surface)

        line_thickness = round(max(1, radius * 2))
        pygame.draw.lines(
            self.surface,
            fill_color.as_int(),
            False,
            [point_a, point_b],
            line_thickness
        )

        if line_thickness > 2:
            orthogonal = [abs(point_b[1] - point_a[1]), abs(point_b[0] - point_a[0])]
            if orthogonal[0] == 0 and orthogonal[1] == 0:
                return

            scale = radius / (orthogonal[0] * orthogonal[0] + orthogonal[1] * orthogonal[1]) ** 0.5
            orthogonal[0] = round(orthogonal[0] * scale)
            orthogonal[1] = round(orthogonal[1] * scale)

            polygon_points = [
                (point_a[0] - orthogonal[0], point_a[1] - orthogonal[1]),
                (point_a[0] + orthogonal[0], point_a[1] + orthogonal[1]),
                (point_b[0] + orthogonal[0], point_b[1] + orthogonal[1]),
                (point_b[0] - orthogonal[0], point_b[1] - orthogonal[1]),
            ]
            pygame.draw.polygon(self.surface, fill_color.as_int(), polygon_points)
            pygame.draw.circle(
                self.surface,
                fill_color.as_int(),
                (round(point_a[0]), round(point_a[1])),
                round(radius),
            )
            pygame.draw.circle(
                self.surface,
                fill_color.as_int(),
                (round(point_b[0]), round(point_b[1])),
                round(radius),
            )

    def draw_polygon(
        self,
        vertices: Sequence[Tuple[float, float]],
        radius: float,
        outline_color: SpaceDebugColor,
        fill_color: SpaceDebugColor,
    ) -> None:
        pygame_vertices = [convert_to_pygame_coordinates(v, self.surface) for v in vertices]

        edge_radius = 2
        pygame.draw.polygon(self.surface, lighten_color(fill_color).as_int(), pygame_vertices)

        if edge_radius > 0:
            for i in range(len(vertices)):
                vertex_a = vertices[i]
                vertex_b = vertices[(i + 1) % len(vertices)]
                self.draw_fat_segment(vertex_a, vertex_b, edge_radius, fill_color, fill_color)

    def draw_dot(
        self, size: float, pos: Tuple[float, float], color: SpaceDebugColor
    ) -> None:
        pygame_position = convert_to_pygame_coordinates(pos, self.surface)
        pygame.draw.circle(self.surface, color.as_int(), pygame_position, round(size), 0)


def get_mouse_position_in_pymunk_coordinates(surface: pygame.Surface) -> Tuple[int, int]:
    mouse_position = pygame.mouse.get_pos()
    return convert_from_pygame_coordinates(mouse_position, surface)


def convert_to_pygame_coordinates(
    point: Tuple[float, float],
    surface: pygame.Surface
) -> Tuple[int, int]:
    if positive_y_is_up:
        return round(point[0]), surface.get_height() - round(point[1])
    else:
        return round(point[0]), round(point[1])


def convert_from_pygame_coordinates(
    point: Tuple[float, float],
    surface: pygame.Surface
) -> Tuple[int, int]:
    return convert_to_pygame_coordinates(point, surface)


def lighten_color(color: SpaceDebugColor):
    brightened = np.minimum(
        1.2 * np.float32([color.r, color.g, color.b, color.a]),
        np.float32([255])
    )
    return SpaceDebugColor(
        r=brightened[0],
        g=brightened[1],
        b=brightened[2],
        a=brightened[3]
    )


def darken_color(color: SpaceDebugColor):
    darkened = np.maximum(
        0.75 * np.float32([color.r, color.g, color.b, color.a]),
        np.float32([0])
    )
    return SpaceDebugColor(
        r=darkened[0],
        g=darkened[1],
        b=darkened[2],
        a=darkened[3]
    )
