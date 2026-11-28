# Battery-limited drone routing around no-fly zones (toy prototype)
![Routes](result_with_nofly.png)
A small mixed-integer model that extends a vehicle-routing formulation I first
wrote in Python for a biogas collection network in western Ethiopia. Two
drone-specific features are added:

1. **Battery limit.** Each sortie (depot -> customers -> depot) may not exceed a
   maximum flight distance. A cumulative-distance variable enforces this and
   also rules out subtours.
2. **No-fly zones.** Polygons that flights may not cross. Pairwise distances are
   shortest paths around the polygons, computed on a visibility graph.

The objective is to minimise total distance flown, with every customer served
once by at most K drones.

## Run

    pip install -r requirements.txt
    python drone_routing.py

This prints the routes and writes `result_with_nofly.png` and `result_baseline.png`.
The default instance has 10 customers, 4 available drones, a 20 km range and two
no-fly zones. All data is synthetic.

## What it shows so far

- With a 14 km range the instance is infeasible: three customers lie more than
  14 km round trip from the depot. The model reports this instead of failing silently.
- At 20 km it serves all customers with 3 sorties (about 50 km total).
- On this random layout the no-fly zones add little distance, because the optimal
  routes mostly avoid them. A harder layout would make them bind more.

## Limitations (honest list)

- Synthetic, hand-made instance; no real drone, traffic or demand data.
- Range is a fixed distance. Real energy use depends on payload, wind and speed.
- No time windows, payload capacity, charging or recharging, or 3D airspace.
- The exact MILP is only practical for small instances. Larger ones would need
  heuristics (e.g. ALNS) or decomposition, which is the algorithmic work I would
  like to do in a PhD.

## Possible next steps

- Energy as a function of payload; time windows; multiple depots.
- Time-varying no-fly zones (spatio-temporal constraints).
- A metaheuristic for 50-200 customers, benchmarked against the exact model.
