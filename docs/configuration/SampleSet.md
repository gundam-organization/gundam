## SampleSet

[< back to parent (Propagator)](Propagator.md)

### Description

### Config options

| Option                          | Type       | Description                                               | Default    |
|---------------------------------|------------|-----------------------------------------------------------|------------|
| [fitSampleList](./Sample.md) | list(json) | list of Sample config                                  |            |
| llhStatFunction                 | string     | name of the stat. LLH function                            | PoissonLLH |

### llhStatFunction entries

 - PoissonLLH
 - BarlowBeestonLiteGaussian, BarlowBeestonLitePoisson, BarlowBeeston (see [BarlowBeeston.md](BarlowBeeston.md))
 - BarlowLLH_BANFF_OA2020 (validation only, see warning below)
 - BarlowLLH_BANFF_OA2021 -> adds `llhConfig` option containing:

| Option               | Type | Description          | Default |
|----------------------|------|----------------------|---------|
| usePoissonLikelihood | bool | replica of the BANFF | false   |
| BBNoUpdateWeights    | bool | replica of the BANFF | false   |


> [!WARNING]
> **Use `BarlowLLH_BANFF_OA2021` for physics fits, not `BarlowLLH_BANFF_OA2020`.**
>
> `BarlowLLH_BANFF_OA2020` reproduces, on purpose, a bug in the old BANFF OA2020 fitter. It exists only for validating against that fit.
> Do not use it for physics results.
>
> In this likelihood, the MC error passed to it (`sqrt(sum(w^2))`) is not squared, so the Barlow-Beeston term uses `sqrt(sqrt(sum(w^2)))/sum(w)` in place of `sqrt(sum(w^2))/sum(w)`.
> As a result, the MC statistical uncertainty is almost entirely missing: an Asimov fit with data POT = MC POT gives errors only slightly larger than `PoissonLLH`, where about √2 × Poisson is expected.
> The result also changes if every weight is rescaled. The option also ignores the `llhConfig` settings, and bins with zero prediction give an infinite likelihood.
>
> `BarlowLLH_BANFF_OA2021` squares the error correctly and contains the later numerical fixes. It is the supported option.
> (See [#1007](https://github.com/gundam-organization/gundam/issues/1007).)
>
> ```yaml
> fitterEngineConfig:
>   likelihoodInterfaceConfig:
>     jointProbabilityConfig:
>       type: BarlowLLH_BANFF_OA2021
> ```

 - Plugin (see `llhSharedLib` option)

| Option       | Type   | Description                                                     | Default |
|--------------|--------|-----------------------------------------------------------------|---------|
| llhSharedLib | string | path to the shared library (.so) with custom LLH function (dev) |         |

