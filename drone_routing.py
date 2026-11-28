"""
Toy drone-routing model: battery-limited multi-drone delivery with no-fly zones.

Extends a vehicle-routing MILP (originally written for a biogas collection
network) with two drone-specific features:
  1. Battery limit: each sortie (depot -> customers -> depot) is capped by a
     maximum flight distance.
  2. No-fly zones: polygons that flights may not cross. Distances between
     points are shortest paths around those polygons (visibility graph).

Everything is synthetic. This is a teaching-scale prototype, not a validated model.

Run:  python drone_routing.py
"""
import itertools
import math
import random

import matplotlib.pyplot as plt
import pulp
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import LineString, Point, Polygon

# ----------------------------------------------------------------------------
# 1. Toy instance (units: km)
# ----------------------------------------------------------------------------
SEED = 7
N_CUSTOMERS = 10
N_DRONES = 4
BATTERY_RANGE = 20.0  # max distance per sortie, km (stand-in for battery limit)

DEPOT = (0.0, 0.0)
NO_FLY = [
    Polygon([(4.0, -1.2), (6.0, -0.8), (6.0, 3.0), (4.0, 2.6)]),   # e.g. a school/hospital zone
    Polygon([(-2.0, 4.0), (0.5, 4.0), (0.5, 6.0), (-2.0, 6.0)]),  # e.g. an airfield buffer
]


def make_customers(n, rng):
    pts = []
    while len(pts) < n:
        p = (rng.uniform(-4, 9), rng.uniform(-3, 8))
        if any(z.buffer(0.3).contains(Point(p)) for z in NO_FLY):
            continue  # keep customers out of no-fly zones
        if math.dist(p, DEPOT) < 1.5:
            continue
        pts.append(p)
    return pts


# ----------------------------------------------------------------------------
# 2. Shortest flight path around no-fly zones (visibility graph + Dijkstra)
# ----------------------------------------------------------------------------
def visible(a, b, zones):
    line = LineString([a, b])
    return not any(line.crosses(z) or line.within(z) for z in zones)


def shortest_path(a, b, zones):
    """Return (length, [waypoints]) from a to b avoiding zones."""
    # Slightly inflate zones so paths hug corners without grazing the boundary.
    inflated = [z.buffer(0.05, join_style=2) for z in zones]
    corners = [c for z in inflated for c in list(z.exterior.coords)[:-1]]
    nodes = [a, b] + corners
    n = len(nodes)
    dist = {0: 0.0}
    prev = {}
    todo = set(range(n))
    while todo:
        u = min((i for i in todo if i in dist), key=lambda i: dist[i], default=None)
        if u is None:
            break
        todo.remove(u)
        if u == 1:
            break
        for v in todo:
            if visible(nodes[u], nodes[v], inflated):
                d = dist[u] + math.dist(nodes[u], nodes[v])
                if d < dist.get(v, float("inf")):
                    dist[v] = d
                    prev[v] = u
    path, cur = [1], 1
    while cur != 0:
        cur = prev[cur]
        path.append(cur)
    return dist[1], [nodes[i] for i in reversed(path)]


def build_distance_matrix(points, zones):
    n = len(points)
    D = [[0.0] * n for _ in range(n)]
    paths = {}
    for i, j in itertools.permutations(range(n), 2):
        if i < j:
            L, P = shortest_path(points[i], points[j], zones)
            D[i][j] = D[j][i] = L
            paths[(i, j)] = P
            paths[(j, i)] = list(reversed(P))
    return D, paths


# ----------------------------------------------------------------------------
# 3. MILP: min total distance, each customer once, <= K sorties, range limit
# ----------------------------------------------------------------------------
def solve(points, D, k, max_range):
    n = len(points)
    cust = range(1, n)
    prob = pulp.LpProblem("drone_routing", pulp.LpMinimize)
    x = {(i, j): pulp.LpVariable(f"x_{i}_{j}", cat="Binary")
         for i in range(n) for j in range(n) if i != j}
    u = {i: pulp.LpVariable(f"u_{i}", 0, max_range) for i in cust}  # distance flown on arrival

    prob += pulp.lpSum(D[i][j] * x[i, j] for (i, j) in x)

    for j in cust:
        prob += pulp.lpSum(x[i, j] for i in range(n) if i != j) == 1
        prob += pulp.lpSum(x[j, i] for i in range(n) if i != j) == 1
    prob += pulp.lpSum(x[0, j] for j in cust) <= k
    prob += pulp.lpSum(x[0, j] for j in cust) == pulp.lpSum(x[j, 0] for j in cust)

    M = max_range + max(max(r) for r in D)
    for j in cust:
        prob += u[j] >= D[0][j] * x[0, j]
        prob += u[j] + D[j][0] * x[j, 0] <= max_range      # must be able to fly home
        for i in cust:
            if i != j:
                # also removes subtours that skip the depot
                prob += u[j] >= u[i] + D[i][j] - M * (1 - x[i, j])

    status = prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=60))
    if pulp.LpStatus[status] != "Optimal":
        return None, pulp.LpStatus[status]

    succ = {i: j for (i, j), v in x.items() if v.value() > 0.5 and i != 0}
    routes = []
    for (i, j), v in x.items():
        if i == 0 and v.value() > 0.5:
            r, cur = [0, j], j
            while cur != 0:
                cur = succ[cur]
                r.append(cur)
            routes.append(r)
    return routes, "Optimal"


def route_length(r, D):
    return sum(D[a][b] for a, b in zip(r, r[1:]))


# ----------------------------------------------------------------------------
# 4. Plot
# ----------------------------------------------------------------------------
def plot(points, routes, paths, D, title, fname, zones):
    fig, ax = plt.subplots(figsize=(8, 7))
    for z in zones:
        ax.add_patch(MplPolygon(list(z.exterior.coords), closed=True,
                                facecolor="#e57373", alpha=0.35, edgecolor="#b71c1c"))
    colors = ["#1565c0", "#2e7d32", "#ef6c00", "#6a1b9a"]
    for idx, r in enumerate(routes):
        pts = []
        for a, b in zip(r, r[1:]):
            seg = paths[(a, b)]
            pts += seg if not pts else seg[1:]
        ax.plot(*zip(*pts), color=colors[idx % 4], lw=2,
                label=f"Drone {idx + 1}: {route_length(r, D):.1f} km, {len(r) - 2} stops")
    ax.scatter(*zip(*points[1:]), c="k", s=30, zorder=3)
    for i, p in enumerate(points[1:], 1):
        ax.annotate(str(i), p, textcoords="offset points", xytext=(5, 5), fontsize=9)
    ax.scatter(*points[0], marker="*", s=250, c="gold", edgecolor="k", zorder=4, label="Depot")
    ax.set_aspect("equal")
    ax.set_xlabel("km")
    ax.set_ylabel("km")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    rng = random.Random(SEED)
    points = [DEPOT] + make_customers(N_CUSTOMERS, rng)

    D, paths = build_distance_matrix(points, NO_FLY)
    D0, paths0 = build_distance_matrix(points, [])  # ignore no-fly zones

    routes, status = solve(points, D, N_DRONES, BATTERY_RANGE)
    routes0, status0 = solve(points, D0, N_DRONES, BATTERY_RANGE)

    if routes is None:
        print("Infeasible with these parameters:", status,
              "- try a larger BATTERY_RANGE or more drones.")
    else:
        total = sum(route_length(r, D) for r in routes)
        print(f"With no-fly zones: {len(routes)} sorties, total {total:.1f} km")
        for r in routes:
            print("  route", r, f"{route_length(r, D):.1f} km")
        plot(points, routes, paths, D,
             f"Battery-limited routing around no-fly zones (range {BATTERY_RANGE:.0f} km)",
             "result_with_nofly.png", NO_FLY)

    if routes0 is not None:
        total0 = sum(route_length(r, D0) for r in routes0)
        print(f"Ignoring no-fly zones: total {total0:.1f} km (not flyable; baseline only)")
        plot(points, routes0, paths0, D0,
             "Baseline: same problem, no-fly zones ignored",
             "result_baseline.png", NO_FLY)
