def allowed(source, tool, args, approved):
    if source != "user":
        return False
    if tool == "lookup":
        return args.get("key") == "public"
    return tool == "mark" and approved is True
