# Emergency Vehicle Routing in El Rehab City with REINFORCE

A policy-gradient (REINFORCE) agent that routes an ambulance, junction by junction, from its base to emergency
incidents on the **real road network of El Rehab City (مدينة الرحاب), New Cairo, Egypt**, while background
traffic is **simulated** in SUMO. The agent is compared with two Dijkstra baselines and a random driver in the
same simulated traffic.

> **Real vs. simulated.** The road network (roads, one-way rules, junction connections, speed limits) and the
> medical points of interest come from OpenStreetMap. The traffic is **synthetic**: SUMO demand files for five
> traffic profiles. Nothing in this project uses real-time or measured traffic data from El Rehab, so all
> response times below are **simulated** response times.

All numbers in this README come from the saved outputs of `Final_of_Policy_base_start.ipynb`
(seed 42, 500 training episodes, 50 test calls per driver).

---

## Contents

1. [Problem](#problem)
2. [How it works](#how-it-works)
3. [Results](#results)
4. [Project structure](#project-structure)
5. [Setup](#setup)
6. [How to run](#how-to-run)
7. [Limitations](#limitations)
8. [Future work](#future-work)
9. [References and attribution](#references-and-attribution)

---

## Problem

When an emergency call arrives, the ambulance has to reach the incident as fast as possible. The shortest
route on an empty map is not always the fastest one when some roads are congested. The question this project
studies is:

> Can a policy trained with REINFORCE, which sees live traffic measurements at every junction, learn to route
> an ambulance to unseen incidents under unseen traffic, and how does it compare with Dijkstra routing?

The objective is **response time** (simulated seconds from dispatch to arrival) and **reliability** (share of
calls that reach the incident within 10 minutes), not route length.

---

## How it works

```
OpenStreetMap ──► SUMO network (rehab.net.xml) ──► road graph (NetworkX)
                                │
                 SUMO + TraCI (synthetic traffic, 1 s steps)
                                │
           Gymnasium environment (RehabEnv): one decision per junction
                                │
        REINFORCE policy (PyTorch)  vs  Dijkstra free-flow / Dijkstra live / Random
```

### 1. Road network

- `data/sumo/rehab.net.xml`, built from OpenStreetMap data of El Rehab City.
- The notebook turns it into a directed graph where **each node is a road (SUMO edge)** and each graph edge is
  an allowed turn from one road to the next. Only roads that allow the `emergency` vehicle class are kept,
  and only the largest strongly connected component is used, so every road can reach every other road.
- Result: **1,034 roads, 2,057 connections, at most 4 choices at a junction.**

### 2. Places

| Item | Source | Value |
|---|---|---|
| Ambulance base | Plus Code `3F5M+58F`, resolved to a road by `geo.py` | road `-156265871` (snapped 1 m) |
| Hospitals | 2 user-defined locations (street midpoint of شارع احمد بن حنبل, Plus Code `3F6W+36`) + 3 OSM hospitals | 5 hospital roads |
| Medical POIs | `rehab_medical_pois.geojson` (OSM) | 32 POIs, 24 linked to a road within 150 m (17 pharmacies, 3 hospitals, 3 clinics, 1 laboratory) |

In this version **every call starts at the ambulance base** (`ALWAYS_START_AT_BASE = True`). Hospitals are
shown on the maps but the hospital transport leg is not part of the evaluated task.

### 3. Incidents and data split

Incident locations are roads at least 30 m long. They are shuffled with seed 42 and split **by location**, so
test incidents are never seen in training:

| Split | Incident roads | Reachable from the base in a 1–7 min free-flow trip |
|---|---|---|
| Train | 440 | 294 |
| Validation | 67 | 53 |
| Test | 169 | 118 |

### 4. Traffic scenarios (simulated)

- 5 traffic profiles: `low`, `moderate`, `heavy`, `peak_hour`, `fluctuating`.
- Demand seeds **1, 2, 3 for training** (15 scenarios) and **101, 102 for testing** (10 scenarios), so test
  traffic is also unseen.
- Each scenario runs 300 s of warm-up so background traffic builds up before the first call. Simulation step
  1 s; scenario end 2,400 s.
- The ambulance is a SUMO `emergency` vehicle with a blue-light device (`has.bluelight.device`), and its speed
  mode is set to 39, which keeps the safe-speed and acceleration checks but lets it ignore right-of-way and red
  lights ([TraCI speed mode](https://sumo.dlr.de/docs/TraCI/Change_Vehicle_State.html)).

### 5. The MDP (Gymnasium environment `RehabEnv`)

**Episode.** One emergency call: the ambulance is inserted at the base and must reach the incident road.

**Action.** At each junction, choose one of the outgoing roads (up to 4). Illegal slots are masked out.
After a choice, SUMO drives the vehicle until it enters that road. To avoid the vehicle "arriving" early on very
short roads, the route also holds a provisional continuation of up to 120 m along the fastest free-flow path.

**State.** For every candidate road, 9 features (shape `4 × 9`) plus a mask:

| # | Feature | Source |
|---|---|---|
| 1 | Road length / 500 m | network |
| 2 | Live mean speed / speed limit | SUMO (live) |
| 3 | Occupancy | SUMO (live) |
| 4 | SUMO travel-time estimate / 120 s (capped at 5) | SUMO (live) |
| 5 | Remaining free-flow time to the target / 300 s | Dijkstra on the network |
| 6 | Progress toward the target (0 on the fastest free-flow path, negative otherwise) | Dijkstra on the network |
| 7 | Cosine between road direction and the direction to the target | geometry |
| 8 | Road visited before in this call | episode memory |
| 9 | Road is the target | — |

**Reward** per decision:

```
r = − (simulated seconds spent) / 60
    + 1.5 × (free-flow seconds gained toward the target) / 60
    − 0.5  if the road was visited before
    + 10   on arrival
    − 10   on failure
```

**Failure** = timeout (600 s), more than 150 decisions, vehicle teleported by SUMO (stuck), dead end, or the
route ended somewhere other than the target.

### 6. Policy and training

- **Policy network:** a shared MLP (9 → 64 → 64 → 1, ReLU, 4,865 parameters) gives a score to each candidate
  road; a masked softmax over the scores gives the action probabilities. Because the same network scores every
  road, it works for any number of choices at a junction.
- **Algorithm:** REINFORCE (Monte-Carlo policy gradient, Williams 1992) with
  discount γ = 0.9, batches of 4 episodes, returns normalised per batch (no learned value baseline),
  entropy bonus 0.01, gradient clipping 1.0, Adam with learning rate 1e-3.
- **Training:** 500 episodes on randomly chosen training scenarios and training incidents.
- **Validation:** every 50 episodes, 10 fixed validation calls with the greedy policy on one fixed training
  traffic scenario. The checkpoint with the best (success rate, then response time) is saved.

### 7. Baselines

| Driver | How it chooses the next road |
|---|---|
| **Dijkstra (free-flow)** | Fastest path using free-flow travel times (length / speed limit). Ignores traffic. |
| **Dijkstra (live traffic)** | Fastest path using SUMO's live travel-time estimates, **computed once at dispatch** (no re-planning). |
| **Random** | Uniformly random legal road. |

All drivers run in the same environment, on the same test calls and the same traffic scenarios.

---

## Results

### Training

| Episode | Training success (last 50 calls) | Mean reward | Validation success (10 calls) | Validation time |
|---|---|---|---|---|
| 50 | 0.36 | −21.75 | 0.60 | 4.8 min |
| 150 | 0.22 | −25.39 | 0.50 | 4.7 min |
| 300 | 0.88 | 1.34 | 0.80 | 3.9 min |
| 400 | 0.94 | 4.60 | 0.90 | 4.1 min |
| 500 | 0.92 | 4.17 | **1.00** | 4.1 min |

Training took about 27 minutes of wall time (including validation) with **0 SUMO crashes**. The saved model is
the episode-500 checkpoint (validation success 1.0 on 10 calls).

![Training curves](merged_results_base/training_curves.png)

### Test (unseen incidents × unseen traffic seeds)

5 profiles × 2 test seeds × 5 calls = 50 calls per driver. Success intervals are Wilson 95% confidence
intervals. Times are for successful calls only.

| Driver | Calls | Success | 95% CI | Mean time | Median time |
|---|---|---|---|---|---|
| REINFORCE | 50 | **90.0%** | 79–96% | 3.70 min | 3.63 min |
| Dijkstra (free-flow) | 50 | **94.0%** | 84–98% | **2.68 min** | 2.57 min |
| Dijkstra (live traffic) | 50 | 88.0% | 76–94% | 2.70 min | **2.51 min** |
| Random | 32 | 21.9% | 11–39% | 7.01 min | 7.62 min |

**Success rate by traffic profile (%)** — 10 calls per profile for each learned/Dijkstra driver:

| Profile | REINFORCE | Dijkstra (free-flow) | Dijkstra (live) | Random |
|---|---|---|---|---|
| low | 100 | 90 | 90 | 33 |
| moderate | 100 | 90 | 90 | 33 |
| heavy | 80 | 90 | 80 | 17 |
| peak_hour | 70 | 100 | 90 | 0 |
| fluctuating | 100 | 100 | 90 | 29 |

**Paired time comparison.** On the 42 test calls that both REINFORCE and Dijkstra (free-flow) completed,
REINFORCE was slower by **+64.5 s on average (median +68.0 s)**: faster in 3 calls, equal in 1, slower in 38.

![Test results](merged_results_base/test_results.png)

![Example route](merged_results_base/example_route.png)

*Example test call in `low` traffic: REINFORCE 3.5 min (red) vs Dijkstra free-flow 2.3 min (blue).*

### What the results show

1. **The policy learned to route.** REINFORCE reaches 90% success on unseen incidents and unseen traffic,
   against 21.9% for a random driver.
2. **Reliability is close to Dijkstra, but the difference is not established.** 90% vs 94% with 50 calls each,
   and the confidence intervals overlap almost completely (79–96% vs 84–98%).
3. **REINFORCE is clearly slower.** About one minute slower than free-flow Dijkstra on 38 of 42 paired calls.
   In an emergency setting this is the more important result: the learned policy is not yet competitive on
   response time.
4. **REINFORCE is weakest under `peak_hour` (70%) and `heavy` (80%) traffic**, the profiles where routing
   matters most. With 10 calls per cell, each call changes the rate by 10 points, so per-profile differences are
   indicative only.
5. **Live-traffic Dijkstra did not beat free-flow Dijkstra** (88% vs 94%, nearly the same mean time: 2.70 vs 2.68 min). Possible reasons are
   that its live travel times are taken once at dispatch and never updated, and that the simulated congestion
   may rarely change the fastest route. This was not tested further.

---

## Project structure

The notebook finds its base folder by looking for a folder that contains `Elrehab/`. Expected layout:

```
<base folder>/
├── Elrehab/
│   ├── Final_of_Policy_base_start.ipynb   # this project (can also sit in the base folder)
│   ├── geo.py                              # Plus Code / street name → SUMO road (required)
│   └── merged_results_base/               # created by the notebook (all outputs)
└── data/
    ├── sumo/
    │   ├── rehab.net.xml                   # SUMO road network of El Rehab (from OSM)
    │   ├── vtypes.add.xml                  # background vehicle types
    │   ├── {profile}_s{seed}.sumocfg       # 25 scenarios: 5 profiles × seeds 1, 2, 3, 101, 102
    │   └── demand/*.rou.xml                # synthetic traffic demand
    └── osm/
        └── rehab_medical_pois.geojson      # medical POIs from OSM
```

### Notebook sections

| Section | Cells | What it does |
|---|---|---|
| 1. Setup | 1–2 | Imports, paths, SUMO configuration, all hyperparameters |
| 2. Network, hospitals, incidents | 3–6 | Road graph, POIs linked to roads, base and hospitals, train/val/test incident split |
| 3. Traffic scenarios | 7–8 | Scenario list (15 train / 10 test), ambulance type, SUMO smoke test |
| 4. Environment | 9–12 | Calls, road features, `RehabEnv`, random-action test |
| 5. REINFORCE agent | 13–15 | Policy network, REINFORCE update, drivers and episode runner |
| 6. Training | 16–18 | Training with validation, training curves, save best model |
| 7. Evaluation | 19–22 | Test against baselines, tables with confidence intervals, plots, route map |

### Outputs (`Elrehab/merged_results_base/`)

| File | Content |
|---|---|
| `reinforce_merged_best.pt` | Best checkpoint (weights + configuration) |
| `reinforce_merged_last.pt` | Weights after the last episode |
| `training_history.csv`, `validation_history.csv`, `train_progress.log` | Training logs |
| `test_results.csv`, `test_summary.csv`, `test_success_by_profile.csv` | Test results |
| `test_routes.json` | Routes of every inserted test call (182 routes) |
| `training_curves.png`, `test_results.png`, `example_route.png` | Figures |
| `medical_places_connected.csv`, `scenario_split.csv` | Linked POIs and scenario split |
| `ev_types.add.xml`, `sumo_errors.log` | Ambulance type and SUMO error log |

---

## Setup

**1. SUMO.** Install SUMO from <https://sumo.dlr.de/docs/Downloads.php> and set the `SUMO_HOME` environment
variable. If `SUMO_HOME` is not set, the notebook uses `C:\Program Files\SUMO`. `sumolib` and `traci` are
imported from `SUMO_HOME/tools`.

**2. Python packages** (in a virtual environment):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install numpy pandas matplotlib networkx shapely gymnasium torch jupyter
```

The results above were produced with PyTorch 2.14.1 and a Windows SUMO install. The policy is small and runs on
the CPU; no GPU is needed.

**3. `geo.py`.** The notebook imports `geo.py` from `Elrehab/` (functions `resolve_place` and
`street_midpoint`). Install whatever packages its own imports need.

---

## How to run

1. Place the notebook in `Elrehab/` (or in the base folder) with the layout above.
2. Open it in Jupyter or VS Code and run all cells in order.
3. Optional environment variables, set before starting Jupyter:

| Variable | Default | Meaning |
|---|---|---|
| `EV_EPISODES` | 500 | Training episodes (use e.g. 40 for a quick smoke test) |
| `EV_TEST_CALLS` | 5 | Test calls per test scenario (10 scenarios) |

On the machine that produced these results, training took about 27 minutes and the test evaluation of all four
drivers about 4.5 minutes. The policy network is tiny, so most of the run time is likely the SUMO simulation.

All random generators are seeded (`SEED = 42`), but SUMO and PyTorch can still give small run-to-run
differences.

---

## Limitations

- **Synthetic traffic.** The demand is simulated and not calibrated against real traffic counts in El Rehab.
  The results say how the methods compare in this simulation, not how they would perform on real streets.
- **Small test set.** 50 calls per driver gives wide confidence intervals; the success-rate gap between
  REINFORCE and Dijkstra cannot be confirmed. Per-profile rates rest on 10 calls each.
- **One training run.** One seed (42) and one training run; variance across training seeds is unknown.
- **Weak validation signal.** Model selection uses 10 calls on a single training traffic scenario, so the chosen
  checkpoint may not be the best on the test distribution.
- **Narrow task.** One ambulance base, base-to-incident trips of 1–7 minutes free-flow, ambulance only. No
  hospital leg, no fire trucks, no road closures.
- **Policy features depend on free-flow Dijkstra.** Features 5 and 6 come from free-flow shortest-path times,
  so the policy gets the same information the free-flow baseline uses, plus live traffic.
- **Weak live baseline.** The live-traffic Dijkstra plans once at dispatch and never re-plans.
- **Random baseline ran fewer calls (32).** Its 10-minute timeouts used up the simulated time of each scenario
  before all 5 calls could run.
- **Occupancy scaling.** Occupancy is divided by 100 only when it is above 1, so values below 1% are kept as
  given and are not on the same scale as larger values.
- **Out-of-date conclusions cell.** The last markdown cell of the notebook ("Results and conclusions") still
  shows numbers from an earlier run with random start points (for example 76% success). The current results are
  the ones in this README and in the outputs of cells 19–20.

---

## Future work

- Reduce response time, not only failures: reward time lost relative to the Dijkstra time, or add a learned
  value baseline (actor-critic) to lower gradient variance.
- Make the live baseline fair: re-plan Dijkstra with live travel times at every junction.
- Stronger evaluation: more test calls, several training seeds, and a paired statistical test on response time.
- Larger task: incident → hospital leg, several bases, fire trucks, and road closures or incidents during the
  trip.
- Calibrate the SUMO demand with real traffic counts if they become available.

---

## References and attribution

- Map data © OpenStreetMap contributors, ODbL 1.0 — <https://www.openstreetmap.org/copyright>
- SUMO — <https://sumo.dlr.de/docs/> ; TraCI — <https://sumo.dlr.de/docs/TraCI.html>
- Gymnasium — <https://gymnasium.farama.org/>
- PyTorch — <https://pytorch.org/docs/stable/>
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement
  learning. *Machine Learning*, 8, 229–256.
- Sutton, R. S. & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.), ch. 13.
