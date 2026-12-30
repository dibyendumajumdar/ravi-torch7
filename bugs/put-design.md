# Preserve source values when Tensor:put writes to shared storage

Proposed fix for [issue #4](https://github.com/dibyendumajumdar/ravi-torch7/issues/4).

## Behaviour

For both `dst:put(index, src, accumulate)` and `torch.put(dst, index, src, accumulate)`,
read source values as they were at the start of the call. The result should
match passing `src:clone()` even when the destination is the source or a view
of the same storage. Keep the destination in place so its other views see
the writes. A source view can therefore look different after the call.

Only the source is frozen. In accumulation mode each addition uses the current
destination value, including earlier additions at repeated indices. Preserve
the existing iteration order, index validation and return value.

## Reproducer

```lua
require 'torch'
for _, add in ipairs{false, true} do
   local x = torch.DoubleTensor{1, 2, 3}
   x:put(torch.LongTensor{3, 2, 1}, x, add)
   print('self', add, table.unpack(x:totable()))

   local a = torch.DoubleTensor{1, 2, 3, 4}
   local src = a:narrow(1, 1, 3)
   local dst = a:narrow(1, 2, 3)
   dst:put(torch.LongTensor{1, 2, 3}, src, add)
   print('views', add, table.unpack(a:totable()))
end
```

Observed on Windows with Lua 5.5 and Ravi using Torch at `a272bf7`.
The views rows show the entire backing vector.

| Case | Accumulate | Before fix | Expected |
| --- | --- | --- | --- |
| Same tensor | false | 1, 2, 1 | 3, 2, 1 |
| Same tensor | true | 5, 4, 4 | 4, 4, 4 |
| Shifted views | false | 1, 1, 1, 1 | 1, 1, 2, 3 |
| Shifted views | true | 1, 3, 6, 10 | 1, 3, 5, 7 |

## Cause

[TensorMath.lua](../TensorMath.lua) checks the one-based Lua indices and
builds a separate zero-based LongTensor. It passes the original source and
destination to [THTensor_(put)](../lib/TH/generic/THTensorMath.c).

The kernel calls `THTensor_(newContiguous)(src)` before its read/write loop.
[THTensor.cpp](../lib/TH/generic/THTensor.cpp) clones a strided source when
needed but retains an already contiguous source. Both shifted views above
are contiguous. The first write changes the second source element before
the loop reads it. Accumulation then produces a running sum.

## Proposed change

In `THTensor_(put)`, after the existing element-count check and index
preparation, replace the single source preparation statement with

```c
/* Read the original source values even when put writes through another view. */
if (src->storage && src->storage == tensor->storage)
  src = THTensor_(newClone)(src);
else
  src = THTensor_(newContiguous)(src);
```

Compare storage objects because different tensor objects, offsets and first
element addresses can still describe overlapping views. The null check keeps
storage-less empty tensors on the existing path. A clone is contiguous and
owns its data. Both branches give the kernel one reference to release with
the existing `THTensor_(free)(src)`. No second copy or extra cleanup is needed.
Keep the binding, index conversion, destination offset calculation and write
loop unchanged. The generic kernel covers all CPU tensor types.

This conservative check also copies disjoint views of one storage. It avoids
a stride-dependent overlap calculation and costs one source-sized temporary
for a contiguous shared source. Non-contiguous sources already require a copy.
Independent contiguous sources still use the retain-only path. Separate storage
objects wrapping overlapping external buffers and direct C callers aliasing
the index with the destination are outside this source-storage guarantee.

## Regression plan

Extend [test/test.lua](../test/test.lua) beside `torchtest.put`. Use fresh
inputs per case and both accumulation flags. Reuse the existing Double, Float,
Int, Byte and Long tensor types and compare exactly.

1. Assert the four explicit results above. Include the default overwrite
   argument and exercise both Lua call forms. Verify the returned tensor is
   the destination and the independent index is unchanged.
2. For a non-contiguous destination, start with a contiguous 2 by 3 matrix
   containing 1 through 6. Use its transpose as destination, the original
   matrix as source and indices 1 through 6. For a non-contiguous source,
   swap the roles. Compare the entire backing matrix against a fresh copy
   with the same view layout and a cloned source. This checks logical order
   as well as writes through the views.
3. Check repeated destinations with `x = {1, 2, 3}`, source x and indices
   `{2, 2, 1}`. Accumulation must give `{4, 5, 3}`. Overwrite must give
   `{3, 2, 3}`. Also check disjoint slices of one storage against the clone
   reference.
4. Retain the independent-storage, empty-index and invalid-input tests.
   Review the independent contiguous branch for absence of a new allocation.
5. Confirm the self and shifted-view tests fail before the change. Rebuild
   Torch and run the focused put tests and full Torch suite on Windows and
   Debian under WSL with Lua 5.5, Ravi interpreted and Ravi JIT auto.