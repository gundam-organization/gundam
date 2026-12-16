# Additive response dials

[< Back to the propagator configuration](Propagator.md)

Additive response dials use precomputed ROOT tables to model migrations between reconstructed bins of a sample with static binning. At each fit point, GUNDAM first evaluates the usual event weights and fills the reconstructed histogram. The additive response then redistributes the weighted yields and can change the total accepted yield. The stored event weights remain available to the rest of the fit.

## Build the reference templates

Let $s_i$ be the initial reconstructed bin, $s_d$ the destination bin, and $r$ the response-bin index. A response bin can select events using additional variables such as true energy or reaction code. The source group $b_{s_i,r}$ contains events with both the initial bin $s_i$ and the response selection $r$.

1. At the nominal point, assign each accepted MC event to its source group $b_{s_i,r}$.
2. Scan one migration parameter $\theta_p$ at a time, keeping the others at their nominal values. At each scan point, apply the event-level migration, reevaluate the selection, and determine each accepted event's destination $s_d$. Keep the event's nominal source group throughout the scan.
3. For each transition, divide the shifted weighted yield assigned to $s_d$ by the nominal weighted yield of the source group.

$$
R_{p,s_i\to s_d,r}(\theta_p)
= \frac{\text{shifted weighted yield from } b_{s_i,r} \text{ accepted in } s_d}
       {\text{nominal weighted yield in } b_{s_i,r}}.
$$

A weighted yield is a sum of event weights. Events that fail the shifted selection contribute to no destination. The diagonal response $R_{p,s_i\to s_i,r}$ measures the share of the original weighted yield that stays in the initial bin. Store one curve per parameter and transition $(s_i,s_d,r)$, with the scanned parameter value on the x-axis and the ratio $R$ on the y-axis.

## Propagate the templates

At the current fit point $\theta$, the source-group yield is

$$
W_{s_i,r}(\theta)=\sum_{e\in b_{s_i,r}}w_e(\theta).
$$

GUNDAM interpolates each available curve at the current value $\theta_p$. The total yield multiplier is

$$
Y_{s_i,r}=\prod_p \max\left(0,\sum_{s_d}R_{p,s_i\to s_d,r}(\theta_p)\right).
$$

The product includes only parameters with loaded curves for this source group. A missing transition contributes zero. The group's total weighted yield after migration is $W_{s_i,r}Y_{s_i,r}$. For example, $Y=0.9$ reduces that group's yield by 10%, $Y=1$ preserves it, and $Y=0$ removes it. A multiplier above one increases the group's weighted yield. The propagation only processes events assigned to initial sample bins, so any contribution from events initially outside the binning must be represented explicitly in the input templates.

For $Y>0$, set $u_{s_i\to s_i,r}=1$. For every other destination, sum the responses relative to the diagonal and clamp the result at zero.

$$
u_{s_i\to s_d,r}
=\max\left(0,\sum_p
\frac{R_{p,s_i\to s_d,r}(\theta_p)}
{\max(0,R_{p,s_i\to s_i,r}(\theta_p))+10^{-4}}
\right),\qquad s_d\ne s_i.
$$

The same denominator applies when the diagonal curve is absent, with its response taken as zero. Normalizing $u$ gives the migration coefficients.

$$
M_{s_i\to s_d,r}
=Y_{s_i,r}\frac{u_{s_i\to s_d,r}}{\sum_j u_{s_i\to j,r}}.
$$

The coefficients sum to $Y_{s_i,r}$. When $Y=0$, all migration coefficients are zero.

GUNDAM fills the histogram by summing unaffected event weights and the migrated contributions $M_{s_i\to s_d,r}W_{s_i,r}$. This avoids subtracting nearly equal yields in bins with few events. The resulting prediction is

$$
N_{s_d}(\theta)
=N_{s_d}^{\mathrm{before}}(\theta)
-\sum_r W_{s_d,r}(\theta)
+\sum_{s_i,r} W_{s_i,r}(\theta)M_{s_i\to s_d,r},
$$

where the sums run over source groups with loaded curves. Events outside these groups retain their original contribution. For the per-bin MC variance, GUNDAM sums the squared weights of unaffected events and adds $M_{s_i\to s_d,r}^2\sum_e w_e^2$ to each destination.

The standard propagator updates independent source groups in parallel when migration parameters change. It reuses the coefficients when the migration parameters stay fixed.

The CPU backend (`--backend CPU`) uses the same curves and migration coefficients. It accumulates the sum of weights and the sum of squared weights per source in the parallel histogram pass, then combines migration contributions before evaluating the likelihood. With static binning and unchanged event weights, it reuses the source sums. It reevaluates only the curves whose parameters changed. Set `useAnalyticGradient: true` in `minimizerConfig` to differentiate both migration coefficients and event weights. The gradient includes the propagated MC variance when the likelihood depends on it. At a clipping boundary, the migration derivative uses the same inactive branch as the standard propagator.

The MPS and CUDA backends also support propagation and analytic gradients. The host evaluates the Additive RF curves and prepares the sparse migration coefficients. The GPU reduces source moments, applies the migration to the prediction and propagates the likelihood adjoints back to the event weights. Only the coefficient adjoints are returned to the host for the direct Additive RF parameter derivatives. MPS uses shared buffers for these coefficient exchanges, while CUDA explicitly transfers the coefficients and adjoints.

### Example

Suppose a source group of weight 5 starts in bin A. At the current parameter value the response to A is 0.7 and the response to B is 0.2. Then $Y=0.9$, $u_A=1$, and $u_B=0.2/(0.7+10^{-4})$. About 3.5 stays in A, 1 moves to B, and 0.5 is lost from acceptance. If a separate group of weight 2 in A has no loaded curves, the final bin contents are about 5.5 in A and 1 in B.

## Configure the response table

Place `additiveResponseConfig` under `likelihoodInterfaceConfig.propagatorConfig` within `fitterEngineConfig`. The sample and parameters must already be defined in `sampleSetConfig` and `parametersManagerConfig`.

```yaml
additiveResponseConfig:
  parameters:
    - {name: shift, parameterSet: migration}
  samples:
    - name: example
      binnedDialsPath: "additive-rf-example.root:migrationCurves:response"
      dialsBinningDefinition:
        - {name: category, valueBranch: sourceCategory}
  dialType: Graph
```

`Graph` selects piecewise-linear interpolation. The default is `Spline` with `options: not-a-knot`. `allowDialExtrapolation` defaults to `false`. Each sample must use static reconstructed binning.

| Branch | ROOT type | Contents |
| --- | --- | --- |
| `parameter` | `Int_t` | Zero-based index in `additiveResponseConfig.parameters` |
| `recoBinOrig` | `Int_t` | Zero-based initial reconstructed-bin index $s_i$ |
| `recoBinAfter` | `Int_t` | Zero-based destination reconstructed-bin index $s_d$ |
| `nomOrig` | `Double_t` | Nominal weighted yield of the source group. Rows with zero yield are skipped. The graph already contains the ratio. |
| Curve branch (here `response`) | `TGraph` | At least two finite knots, with strictly increasing parameter values |
| Response selection branches | Numeric scalars | Values or interval bounds declared in `dialsBinningDefinition` |

By default, the reconstructed-bin indices follow the sample's histogram bin order. If the table uses a different order for a Cartesian binning, supply `axes` under the response sample, as a list of `{name, edges}` entries in table order. The last axis varies fastest. The edges must match the sample binning.

With `dialsBinningDefinition`, `name` refers to an event variable. Use `valueBranch` for equality or `minValueBranch` and `maxBranchValue` together for a half-open interval. Rows with identical selections share a response bin $r$. Each combination of parameter, initial bin, destination bin and response bin can appear only once.

For an existing table with indexed response bins, use `binning` instead of `dialsBinningDefinition`. The tree's `responseBin` branch gives the zero-based index into that binning. The ROOT file must also store the matching inline binning definition as JSON in a `TObjString` named `<treePath>_responseBinning`. If no response binning is configured, there is one inclusive response bin per initial reconstructed bin.

The three [ROOT source forms for binned dials](Dial.md#binned-dials-stored-in-a-root-tree) also apply to additive samples. For tables using the legacy configuration, set `additiveResponseConfig.filePath` and omit the per-sample source. GUNDAM then uses the sample name as the tree path and `graph` as the curve branch.

The notation and template construction follow the [feature PR](https://github.com/gundam-organization/gundam/pull/1098).
