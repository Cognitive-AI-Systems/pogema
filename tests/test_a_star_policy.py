import numpy as np
import pytest

from pogema import AStarAgent, BatchAStarAgent, GridConfig, pogema_v0


def test_astar_agent_basic_pathfinding():
    """AStarAgent should reach the target on a simple open map."""
    gc = GridConfig(
        map="....\n....\n....\n....",
        agents_xy=[[0, 0]],
        targets_xy=[[3, 3]],
        observation_type='POMAPF',
        on_target='finish',
        max_episode_steps=64,
    )
    env = pogema_v0(gc)
    obs, info = env.reset()

    agent = AStarAgent()
    for _ in range(64):
        action = agent.act(obs[0])
        obs, rewards, terminated, truncated, infos = env.step([action])
        if all(terminated) or all(truncated):
            break

    assert rewards[0] == 1.0


def test_stuck_agent_avoids_walls():
    obstacles = np.ones((3, 3), dtype=bool)
    obstacles[1, 1] = False
    obs = dict(xy=(0, 0), target_xy=(0, -2), obstacles=obstacles, agents=np.zeros_like(obstacles))
    agent = AStarAgent()
    assert agent.act(obs) == 0
    assert agent.act(obs) == 0  # No exit.

    obstacles[1, 0] = False
    for occupied in (False, True):
        obs['agents'][1, 0] = occupied
        assert agent.act(obs) == 3  # The only exit is to the left.


def test_stuck_batch_agents_use_separate_random_streams():
    empty = np.zeros((3, 3), dtype=bool)
    obs = dict(xy=(0, 0), target_xy=(0, 1), obstacles=empty, agents=empty)
    batch = BatchAStarAgent()
    actions = [batch.act([obs, obs]) for _ in range(12)]
    assert any(a != b for a, b in actions)

    batch.reset_states()
    assert [batch.act([obs, obs]) for _ in range(12)] == actions


def test_astar_agent_clear_state():
    """clear_state() should allow reuse across episodes without error."""
    gc = GridConfig(
        map="....\n....\n....\n....",
        agents_xy=[[0, 0]],
        targets_xy=[[1, 1]],
        observation_type='POMAPF',
        on_target='finish',
        max_episode_steps=64,
    )
    env = pogema_v0(gc)

    agent = AStarAgent()

    for _episode in range(3):
        obs, info = env.reset()
        agent.clear_state()
        for _ in range(64):
            action = agent.act(obs[0])
            obs, rewards, terminated, truncated, infos = env.step([action])
            if all(terminated) or all(truncated):
                break


def test_astar_agent_detects_teleport():
    """AStarAgent should raise if the agent teleports between calls."""
    gc = GridConfig(
        map="......\n......\n......\n......\n......\n......",
        agents_xy=[[0, 0], [5, 5]],
        targets_xy=[[5, 5], [0, 0]],
        observation_type='POMAPF',
        on_target='finish',
        max_episode_steps=64,
    )
    env = pogema_v0(gc)
    obs, _ = env.reset()

    agent = AStarAgent()
    # Move agent 0 a few steps to build up distance from origin
    for _ in range(3):
        action = agent.act(obs[0])
        obs, _, terminated, truncated, _ = env.step([action, 0])
        if all(terminated) or all(truncated):
            break

    # Feed agent 1's observation (at relative (0,0)) — agent 0 has moved ~3 steps away
    with pytest.raises(IndexError, match="moved more than 1 step"):
        agent.act(obs[1])


def test_batch_astar_agent():
    """BatchAStarAgent should handle multiple agents and reach targets."""
    gc = GridConfig(
        map="......\n......\n......\n......\n......\n......",
        agents_xy=[[0, 0], [0, 5]],
        targets_xy=[[5, 5], [5, 0]],
        observation_type='POMAPF',
        on_target='finish',
        max_episode_steps=128,
    )
    env = pogema_v0(gc)
    obs, _ = env.reset()

    batch_agent = BatchAStarAgent()
    solved = False
    for _ in range(128):
        actions = batch_agent.act(obs)
        obs, rewards, terminated, truncated, infos = env.step(actions)
        if all(terminated) or all(truncated):
            solved = any(r > 0 for r in rewards)
            break

    assert solved


def test_batch_astar_agent_reset_states():
    """reset_states() should clear all agent state."""
    batch_agent = BatchAStarAgent()

    gc = GridConfig(
        map="....\n....\n....\n....",
        agents_xy=[[0, 0]],
        targets_xy=[[1, 1]],
        observation_type='POMAPF',
        on_target='finish',
        max_episode_steps=64,
    )
    env = pogema_v0(gc)

    for _episode in range(2):
        obs, _ = env.reset()
        batch_agent.reset_states()
        assert len(batch_agent.astar_agents) == 0
        for _ in range(64):
            actions = batch_agent.act(obs)
            obs, rewards, terminated, truncated, infos = env.step(actions)
            if all(terminated) or all(truncated):
                break


def test_grid_memory_expansion():
    """GridMemory should expand when updating with distant coordinates."""
    from pogema.a_star_policy import GridMemory

    gm = GridMemory(start_r=2)
    obstacles = np.zeros((5, 5), dtype=bool)
    # Update at the origin — should fit in initial memory
    gm.update(0, 0, obstacles)
    assert not gm.is_obstacle(0, 0)

    # Update far from center — should trigger expansion
    gm.update(100, 100, obstacles)
    assert not gm.is_obstacle(100, 100)
