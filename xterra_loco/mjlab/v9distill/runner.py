"""Runner that passes every action through the joint-limit guard before the env sees it (the env's last_action observation is
the guarded action, as in deployment). PPO keeps the unguarded distribution."""
from __future__ import annotations

from xterra_loco.mjlab.tasks.velocity.config.dhav1w import Dhav1wNanGuardRunner
from xterra_loco.mjlab.v9distill.guard import Guard


class GuardRunner(Dhav1wNanGuardRunner):
    def __init__(self, env, *args, **kwargs):
        step, get = env.step, env.get_observations
        guard = Guard().to(env.unwrapped.device).eval()
        last: dict = {}

        def get_observations():
            obs = get()
            last["x"] = obs["actor"]
            return obs

        def guarded_step(actions):
            if "x" not in last:
                get_observations()
            out = step(guard(last["x"], actions))
            last["x"] = out[0]["actor"]
            return out

        env.step, env.get_observations = guarded_step, get_observations
        super().__init__(env, *args, **kwargs)
        print("[v9d] actions pass through the joint-limit guard", flush=True)
