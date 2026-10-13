import fcntl, sys
path = sys.argv[1]
with open(path + ".lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    lines = open(path).read().splitlines()
    lines = [l for l in lines if l.strip()]
    if not lines: sys.exit(1)
    print(lines[0])
    open(path, "w").write("\n".join(lines[1:]) + ("\n" if len(lines) > 1 else ""))
