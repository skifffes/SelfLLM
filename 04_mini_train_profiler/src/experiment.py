from minigpt_lab import benchmark


def run(core, cfg, out, env, deadline):
    def cases(amp):
        half = cfg["batch"] // 2
        shape, counts = cfg["shape"], (half, half)
        yield shape, counts, ("fp32", False, 1, "sdpa")
        if amp != "fp32":
            yield shape, counts, (amp, False, 1, "sdpa")
        yield shape, counts, (amp, True, 1, "sdpa")
        yield shape, counts, (amp, False, cfg["accum"], "sdpa")
        yield shape, counts, (amp, False, 1, "manual")

    return benchmark(cfg, out, env, deadline, cases, core.microbatch)
