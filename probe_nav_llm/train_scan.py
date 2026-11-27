"""Behavior cloning followed by episodic Q-learning in the scan planner's geometry."""
import argparse
from pathlib import Path

import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory

from probe_nav_llm.patient import BODY_MODELS, patient
from probe_nav_llm.scan_policy import (
    ACTIONS, EXPERT, SHAPE, available, endpoints, greedy_action, position_bin, scan_order)
from probe_nav_llm.sofa_scan import CLEAR, INDENTATION, Scan


def demonstrations():
    # Observe row traversals from the original motion controller, from each
    # possible entry bin. Count labels, with a uniform Dirichlet prior.
    counts = np.ones(SHAPE)
    skin = patient()
    center = (.08, .05)
    points = endpoints(*center)
    for start_bin, start in enumerate(points):
        expert = Scan(skin)
        expert.tip = (CLEAR, *start)
        expert.target(.1, *center)
        mask, location = 0, start_bin
        last_endpoint = None
        for phase, tip in expert.steps:
            if phase not in ('lower', 'sweep'):
                continue
            idx = position_bin(tip[1:], points)
            if np.linalg.norm(points[idx] - tip[1:]) > 1e-8 or idx == last_endpoint:
                continue
            if last_endpoint is not None and idx == last_endpoint ^ 1:
                counts[mask, location, last_endpoint] += 1
                mask |= 1 << (last_endpoint // 2)
                location = idx
            last_endpoint = idx
        if mask != 7:
            raise RuntimeError('Incomplete raster demonstration')
    return counts / counts.sum(axis=2, keepdims=True)


def scenarios(regions, rng, repeats):
    """Sample region offsets and measure contact-path lengths on both meshes."""
    cases = []
    for body in BODY_MODELS:
        skin = patient(body)
        for name, pose in regions.items():
            if name == 'home':
                continue
            for _ in range(repeats):
                center = np.array([pose['y'], pose['z']]) + rng.uniform(-.003, .003, 2)
                points = endpoints(*center)
                cost = np.zeros((ACTIONS, ACTIONS))
                for i in range(ACTIONS):
                    for j in range(i):
                        yz = np.linspace(points[i], points[j], 17)
                        height = [skin.height(y,z)-INDENTATION for y,z in yz]
                        xyz = np.column_stack((height, yz))
                        cost[i,j] = cost[j,i] = np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()
                entry = center + rng.uniform(-.14, .14, 2)
                travel = np.linalg.norm(points-entry, axis=1)
                cases.append((position_bin(entry, points), travel, cost))
    return cases


def transition_cost(case, mask, location, action):
    _, approach, surface = case
    transfer = approach[action] if mask == 0 else surface[location, action]
    return transfer + surface[action, action ^ 1]


def train(cloned, cases, rng, episodes):
    # Initialize action preferences from the fitted categorical imitation policy.
    q = np.log(cloned) * .1
    for episode in range(episodes):
        case = cases[rng.integers(len(cases))]
        mask, location = 0, case[0]
        epsilon = max(.12, 1 - episode / (episodes * .75))
        while mask != 7:
            actions = available(mask)
            action = (rng.choice(actions) if rng.random() < epsilon
                      else greedy_action(q, mask, location))
            # One newly covered row per action, with a path-length penalty in cm.
            reward = 5 - 100 * transition_cost(case, mask, location, action)
            after = mask | (1 << (action // 2))
            end = action ^ 1
            backup = reward if after == 7 else reward + max(q[after, end, available(after)])
            q[mask, location, action] += .025 * (backup - q[mask, location, action])
            mask, location = after, end
    return q


def mean_path(scores, cases):
    lengths = []
    for case in cases:
        mask, location = 0, case[0]
        length = 0.
        for action in scan_order(scores, location):
            length += transition_cost(case, mask, location, action)
            mask |= 1 << (action // 2)
            location = action ^ 1
        lengths.append(length)
    return float(np.mean(lengths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--regions', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--episodes', type=int, default=40000)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    config = args.regions or Path(get_package_share_directory('probe_nav_llm'))/'config/regions.yaml'
    regions = yaml.safe_load(config.read_text())['regions']
    rng = np.random.default_rng(args.seed)
    cloned = demonstrations()
    assert all(tuple(scan_order(cloned, i)) == EXPERT for i in range(ACTIONS))
    cases = scenarios(regions, rng, 8)
    q = train(cloned, cases, rng, args.episodes)
    held_out = scenarios(regions, np.random.default_rng(args.seed + 1), 5)
    bc_path, rl_path = mean_path(cloned, held_out), mean_path(q, held_out)
    np.savez_compressed(args.output, q=q, cloned=cloned, seed=args.seed, episodes=args.episodes)
    print(f'{len(cases)} training cases, {args.episodes} episodes, {len(held_out)} held-out cases')
    print(f'Mean approach + surface path: cloning {1000*bc_path:.1f} mm, RL {1000*rl_path:.1f} mm')


if __name__ == '__main__':
    main()
