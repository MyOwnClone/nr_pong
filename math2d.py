from dataclasses import dataclass

@dataclass
class Vector2d:
    x : int
    y : int

@dataclass
class Circle:
    pos     : Vector2d
    radius  : int

@dataclass
class Line:
    points: list[Vector2d]

@dataclass
class LineSegment(Line):
    pass

@dataclass
class Rectangle:
    center: Vector2d
    width: int
    height: int


# the clamping method from the https://www.geeksforgeeks.org/dsa/check-if-any-point-overlaps-the-given-circle-and-rectangle/, adapted by me
def rect_circle_collision_clamp(rect: Rectangle, c: Circle):
    # top left corner
    x1 = rect.center.x - rect.width//2
    y1 = rect.center.y - rect.height//2

    # bottom right corner
    x2 = rect.center.x + rect.width//2
    y2 = rect.center.y + rect.height//2

    # either circle's center (if circle is on the left of the rect) or rectangle's edge (if circle is on the right of the rect)
    # symmetrically applies to y coord too
    min_x = min(c.pos.x, x2)
    min_y = min(c.pos.y, y2)

    # if min was circle's center (circle is on the left of the rect), max will make the result the left rect edge (cause circle is on the left of the rect, so rect's edge is more on the right and max chooses that)
    # if min was rect's right edge (circle was on the right of the rect), then max will not change it because x1 is left edge and therefore smaller than min
    closest_x = max(min_x, x1)
    closest_y = max(min_y, y1)

    # pythagora's law - if the distance between closest'rect edge and circle's center is smaller than circle's radius -> collision
    diff_x = closest_x - c.pos.x # do not need to do abs() because we will ^2 the value
    diff_y = closest_y - c.pos.y # do not need to do abs() because we will ^2 the value

    return (diff_x**2 + diff_y**2) < (c.radius**2)