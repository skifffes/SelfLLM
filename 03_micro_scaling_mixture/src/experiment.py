from minigpt_lab import benchmark


def run(core, cfg, out, env, deadline):
    def cases(amp):
        for shape in cfg["shapes"]:
            for ratio in cfg["ratios"]:
                yield shape, core.mixture(cfg["batch"], ratio), (amp, False, 1, "sdpa")

    return benchmark(cfg, out, env, deadline, cases)
