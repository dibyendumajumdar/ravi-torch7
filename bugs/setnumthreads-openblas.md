# torch.setnumthreads does not set the thread count of OpenBLAS

At c3d31ca, `torch.setnumthreads(n)` calls `THSetNumThreads`, which sets the OpenMP
thread count and, in a build with MKL, the MKL one. With OpenBLAS, which is what Suravi
uses on Linux and Windows, the BLAS library keeps its own thread pool and is not told.
It goes on using one thread for every core.

For large matrices that is what is wanted. For small ones the cost of waking the
threads is far above the work, and the more cores the machine has the slower it gets.

Reproduce on a machine with many cores (16 here), from `ravi-torch7-demos/char-gpt`,
whose `train.lua` calls `torch.setnumthreads(4)`:

```sh
lua train.lua -sample 0 -iters 100
OPENBLAS_NUM_THREADS=4 lua train.lua -sample 0 -iters 100
```

**Actual** On Debian (WSL, 16 cores, OpenBLAS with pthreads) the first command takes
about 1400 ms a step and the second about 31 ms. The call to `torch.setnumthreads(4)`
makes no difference to the first.

**Expected** `torch.setnumthreads(n)` limits the BLAS threads too, as it already does
for MKL, so that the first command runs at the speed of the second.

**Fix** In `lib/TH/CMakeLists.txt`, after BLAS is found, check whether the BLAS library
has the function `openblas_set_num_threads` and define `TH_BLAS_OPEN` if so. Checking for
the function, not for the name of the library, also covers an OpenBLAS found under
another name, and leaves other BLAS libraries alone. In `lib/TH/THGeneral.c`,
`THSetNumThreads` calls `openblas_set_num_threads(num_threads)` under that define.

Not changed: `torch.getnumthreads` still reports the OpenMP count, and the default
when `setnumthreads` is never called is still one thread for every core in both pools.
A program with small tensors has to call `torch.setnumthreads` (or set
`OMP_NUM_THREADS`, which both pools read at start).

**Acceptance** The first command above runs at about the speed of the second on Debian.
The same check on Windows. The Torch tests pass, with a new test that
`setnumthreads` and `getnumthreads` agree and that BLAS results are the same before
and after changing the count.
