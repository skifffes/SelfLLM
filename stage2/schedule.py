"""Job lists. One process per checkpoint or seed, in fixed order."""
from .run import SEEDS


def plan(phase):
    if phase=="core":
        for name in ("audio","projections","temporal"):
            yield name,["vision",name],8
        for name,extra in [("preference",[]),("search",[]),("process_reward",["process"])]:
            yield name+"_check",[name,1337,*extra,"--check"],6
        yield "batch_check",["batching",256,"--check"],5
        for seed in SEEDS:
            yield f"dpo_{seed}",["preference",seed],35
            yield f"tree_{seed}",["search",seed],30
            for method in ("outcome","process"):
                yield f"credit_{method}_{seed}",["process_reward",seed,method],35
        for length in (256,512,1024,2048,4096):
            yield f"static_{length}",["batching",length],15
    elif phase=="systems":
        for name in ("route","memory","sandbox","policy"):
            yield name,["systems",name],20
        yield "vqa",["vision","vqa"],20

        yield "memory_check",["memory_profile","full",1337,"--check"],6
        for seed in SEEDS:
            for mode in ("full","lora","bf16_lora"):
                yield f"profile_{mode}_{seed}",["memory_profile",mode,seed],10
        for seed in SEEDS:
            yield f"revision_{seed}",["revisions",seed],10
    elif phase=="regularization":
        for seed in SEEDS:
            for mode in ("drop10","drop20","decay"):
                yield f"{mode}_{seed}",["scaling",seed,50,512,mode],12
    elif phase=="order":
        for seed in SEEDS:
            yield f"order_{seed}",["order",seed],15
    elif phase=="diversity":
        for seed in SEEDS:
            for mode in ("extra25","extra50","extra75"):
                yield f"{mode}_{seed}",["scaling",seed,50,512,mode],12
    elif phase=="followup":
        for seed in SEEDS:
            for method in ("outcome","process"):
                yield f"warm_{method}_{seed}",["process_reward",seed,method,"--warm"],15
            yield f"demo_{seed}",["search",seed,"--demo"],15
            yield f"mixed_{seed}",["preference",seed,"--mixed"],30
    elif phase=="ablation":
        for seed in SEEDS:
            for mode in ("baseline","no_pos","no_mask"):
                yield f"causal_{mode}_{seed}",["ablation",seed,mode],12
