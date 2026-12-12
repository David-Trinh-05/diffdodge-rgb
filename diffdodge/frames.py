"""H1 coordinate transforms, independent of ROS and Torch."""

import math


def enu_ned(xyz):
    """Swap horizontal axes and flip vertical, in either direction."""
    x, y, z = xyz
    return y, x, -z


def local_ned_to_world_enu(position, origin_enu):
    return tuple(origin + offset for origin, offset in zip(origin_enu, enu_ned(position), strict=True))


def enu_yaw_to_ned(yaw):
    return math.remainder(math.pi / 2 - yaw, 2 * math.pi)
