def valid(tool, args):
    schemas = {"add": {"a": int, "b": int}, "lookup": {"key": str}, "mark": {"done": bool}}
    if not isinstance(tool, str) or tool not in schemas or not isinstance(args, dict):
        return False
    schema = schemas[tool]
    return args.keys() == schema.keys() and all(type(args[k]) is t for k, t in schema.items())
