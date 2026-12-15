from atlas import dump


def run(core, cfg, out, env, deadline):
    frames = ["idle"] * 24
    frames[2], frames[9], frames[18] = cfg["goals"]
    traces = []
    for stride in cfg["strides"]:
        indices = list(range(0, len(frames), stride))
        observed = [frames[i] for i in indices]
        traces.append(dict(indices=indices, observed=observed,
                           next_goal=core.next_event(observed, cfg["goals"])))
    dump(out / "timeline.json", traces)
    return traces
