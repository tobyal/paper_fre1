p = "/mnt/sda/ubuntu/lkx/papers/paper_fre1/scripts/run_baselines.py"
s = open(p).read()
if "set_num_threads" not in s:
    s = s.replace("import torch\n", "import torch\ntorch.set_num_threads(4)\ntorch.backends.cuda.matmul.allow_tf32 = True\ntorch.backends.cudnn.allow_tf32 = True\n", 1)
s = s.replace("if ep % 25 == 0", "if ep % 10 == 0")
open(p, "w").write(s)
print("Patched run_baselines.py OK")
