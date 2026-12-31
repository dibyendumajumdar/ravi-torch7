# torch.test logNormal intermittently rejects a valid sample mean

At a7ab4cf, the test in `test/test.lua` compares the log mean of 100 samples
with a fixed tolerance of 0.02. The following draw reproduces the failure.

```lua
require 'torch'
torch.manualSeed(211)
local mean, std = torch.uniform(), 0.1 * torch.uniform()
local t = torch.FloatTensor(10, 10):logNormal(mean, std):log()
print(mean, std, t:mean(), math.abs(t:mean() - mean))
```

**Actual** The error is about 0.022132. The assertion fails with "mean is wrong".
The standard error here is 0.009135, so this is only 2.42 standard errors.
The test result depends on earlier draws in the suite.

**Expected** The test should check both the mean and standard deviation
reliably, independently of test order, without changing the default generator.

**Proposed fix** Use a private seeded generator, fixed nontrivial parameters
and 4,096 samples. With standard deviation 0.1 the mean's standard error
is 0.0015625, so even a tighter tolerance of 0.01 allows 6.4 standard
errors. Keep the FloatTensor and logarithmic transformation. Leave the
distribution implementation alone.

**Acceptance** Repeated runs with different global seeds pass both checks.
A significant shift in either parameter still fails.