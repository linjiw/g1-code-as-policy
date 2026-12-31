"""Six teaching examples with synthetic inputs for Python 3.10+.

These independent sketches explain navigation principles.
The full simulation controller runs separately.
Distances are in metres and time is in seconds.
"""


def turn_speed(cruise, curvature, side_limit):
    """Cap speed so lateral acceleration stays within budget."""
    from math import sqrt

    if curvature == 0:
        return cruise
    limit = sqrt(side_limit / abs(curvature))
    return min(cruise, limit)


def supported_steps(sites, foot_radius, margin):
    """Keep round footprints inside the supporting surface."""
    needed = foot_radius + margin
    return [
        (x, y)
        for x, y, edge_distance in sites
        if edge_distance >= needed
    ]


def duck_height(beam, upright, lowest, margin):
    """Find the tallest feasible posture under a beam."""
    height = min(upright, beam - margin)
    if height < lowest:
        return None
    return height


def arc_clears(peak, start, end, height, margin):
    """Check a flat obstacle on a unit span from 0 to 1."""
    if not 0 <= start <= end <= 1:
        raise ValueError("Obstacle lies outside the span")
    # A concave arc is lowest at one of the two edges.
    low = min(4 * peak * x * (1 - x) for x in (start, end))
    return low >= height + margin


def visit_count(path, goals, radius):
    """Count targets reached in order along a sampled path."""
    from math import dist

    done = 0
    for xy in path:
        if done < len(goals) and dist(xy, goals[done]) <= radius:
            done += 1
    return done


def combine_ranges(depth, lidar):
    """Fuse aligned radial depth columns and lidar beams."""
    from math import isfinite

    result = []
    for column in zip(*depth, lidar, strict=True):
        valid = (r for r in column if r > 0 and isfinite(r))
        result.append(min(valid, default=None))
    return result


def main():
    print("Teaching examples using synthetic inputs")
    print("Turn speed in m/s", turn_speed(3, -0.5, 2))

    sites = [(1, 2, 0.09), (3, 4, 0.32)]
    print("Supported steps", supported_steps(sites, 0.1, 0.05))
    print("Height in m", duck_height(1.3, 1.7, 0.9, 0.1))
    print("Arc clears", arc_clears(0.5, 0.3, 0.7, 0.3, 0.05))

    path = [(1, 1), (2, 1), (2, 3)]
    goals = [(2, 1), (2, 3)]
    print("Targets reached", visit_count(path, goals, 0.15))

    depth = [[1.2, 0, 5], [1.3, 2.2, 4]]
    lidar = [1.5, 1.9, 0]
    print("Ranges in m", combine_ranges(depth, lidar))


if __name__ == "__main__":
    main()
