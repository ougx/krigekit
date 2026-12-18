# C API reference (`kriging_capi.F90`, `kriging_capi_common.F90`, `kriging_st_capi.f90`)

This page documents the exported C ABI listed in
`src/krigekit/kriging.def`.  The ABI wraps the spatial `t_kriging`,
indicator `t_kriging_indicator`, and space-time `t_kriging_st` Fortran types.

Every status-returning function returns `int ierr`: `0` means success and any
non-zero value means failure.  On failure, call `krige_get_last_error` for the
message.  Object handles are opaque 64-bit registry slot indices, not raw
pointers.

## Conventions

| Convention | Detail |
|---|---|
| Handle type | `int64_t`; pass by value except create/destroy, which take `int64_t *`. |
| Boolean flags | `int`: `0=false`, `1=true`. |
| Strings | Null-terminated C strings. |
| Point arrays | C/PInvoke callers pass row-major `(npoint, ndim)` memory, e.g. `[x0,y0,x1,y1,...]`. The Fortran dummy arguments are declared as column-major `(ndim, npoint)`, which is the same raw memory layout. |
| Other arrays | Shapes below are caller-facing flat buffer shapes unless marked otherwise. |
| Indexing | Public variable, block, and category indices are 1-based unless a result buffer description explicitly says 0-based. |
| Optional arrays | Some simulation pointers may be `NULL`; most other array arguments must point to valid storage with the documented extent. |

## Argument definitions

Arguments are inputs unless marked **out** or **in/out**.  An extent argument
with a `_c` suffix describes the caller's buffer and must match the
corresponding object dimension.  Array shapes are shown beside each function
declaration below.

### Common and initialization arguments

| Argument | Definition |
|---|---|
| `handle` | Opaque object identifier returned by a create function.  Pass it by value to ordinary calls.  Create writes it through `int64_t *handle` (**out**); destroy consumes and zeros it through the same pointer (**in/out**). |
| `buffer` | Caller-owned character buffer that receives the last error message (**out**). |
| `nbuf` | Capacity of `buffer`, including space for the terminating null byte. |
| `out` | Caller-owned result buffer (**out**); its meaning and required extent are stated by the individual getter. |
| `n` | Function-specific item count.  In getters declared with `int *n`, receives the queried count (**out**). |
| `ndim` / `ndim_c` | Number of spatial coordinate components.  Spatial objects support 1 to 3 dimensions; an ST observation adds time as one extra component.  The `_c` form is the coordinate width supplied by the caller and must match the object. |
| `nvar` / `nvar_c` | Number of variables, at least 1.  The `_c` form is the variable extent of a supplied or returned buffer and must match the initialized object. |
| `ndrift` / `ndrift_c` | Number of external-drift terms; use 0 when no drift is configured.  The `_c` form is the drift width in the supplied buffer and must match `ndrift`. |
| `unbias` | `1` adds unbiasedness constraints (ordinary kriging/cokriging); `0` selects simple kriging and uses each variable's `sk_mean`. |
| `nsim` / `nsim_c` | Number of conditional realizations.  `0` selects estimation; a positive value selects simulation.  `_c` is a caller-buffer extent and must equal the configured positive count, except result getters use `max(1, nsim)`. |
| `anisotropic_search` | Boolean flag enabling rotation and anisotropy scaling for neighbor search.  With `varying_vgm`, each target block searches with its own auto-variogram's ellipse (first non-nugget structure) and the angles and ratios given to `krige_set_search` are ignored. |
| `weight_correction` | Boolean flag applying the nonnegative, sum-to-one weight correction for a single-variable solve. |
| `use_old_weight` | Boolean flag reusing previously supplied or stored weights instead of assembling and solving a new system.  It is mutually exclusive with `store_weight` and `pf_cache`. |
| `store_weight` | Boolean flag retaining computed neighborhoods, weights, and variances for later reuse.  It is mutually exclusive with `use_old_weight`. |
| `cross_validation` | Boolean flag enabling leave-one-out cross-validation.  It cannot be combined with simulation (`nsim > 0`). |
| `write_mat` | Boolean debug flag that writes assembled kriging matrices. |
| `neglect_error` | Boolean flag that continues after a per-block solver failure and records a failed/NaN result instead of aborting the entire solve. |
| `varying_vgm` | Boolean flag enabling a separate spatial variogram for each target block.  Set models with `krige_set_vgm_block`; factor caching is disabled in this mode.  Combined with `anisotropic_search`, it also gives each block its own search ellipse. |
| `std_ck` | Cokriging constraint choice when `nvar > 1` and `unbias=1`: `1` creates one constraint per variable; `0` uses one combined Isaaks--Srivastava constraint plus the legacy local-mean correction. |
| `verbose` | Boolean flag enabling progress and diagnostic output. |
| `pf_cache` | Boolean flag enabling the persistent between-solve factorization cache.  It is mutually exclusive with `use_old_weight`. |
| `weight_file` | Null-terminated path used to read or write weights.  An empty string selects the in-memory weight-store workflow where applicable. |
| `bounds` | Two-element `[lower, upper]` clipping limits applied to estimates.  Use suitably large magnitudes for no effective clipping. |
| `seed` | Random-number seed.  `0` leaves the Fortran generator unseeded by this call; a nonzero value requests repeatable initialization. |
| `ncat` | Number of indicator categories, from 1 through `nvar`; variables after `ncat` are continuous secondary covariates. |

### Observation, transform, and variogram arguments

| Argument | Definition |
|---|---|
| `ivar`, `jvar` | One-based variable indices.  Together they identify a direct variogram (`ivar == jvar`) or cross-variogram (`ivar != jvar`).  The special `ivar < 0` accepted by `krige_set_grid_drift` broadcasts drift to every target variable. |
| `nobs` | Number of observations for `ivar`; it is also the first extent of caller-facing observation arrays. |
| `coord` | Point coordinates in caller-facing row-major order.  Spatial rows contain `ndim_c` values; ST observation rows contain `ndim + 1` values with time last. |
| `value` | Observation or transform input values.  In `krige_transform_score_to_value` it is an **out** buffer. |
| `variance` | Measurement-error variance for each observation or gradient constraint; use zero for exact data. |
| `sk_mean` | Known mean for simple kriging.  It is ignored when `unbias != 0`. |
| `drift` / `drift_ext` | External-drift design values.  `drift` holds observation or target drift rows; `drift_ext` holds the difference in drift terms associated with each gradient pair. |
| `zmin`, `zmax` | Lower and upper data-space limits used when extrapolating a score transform beyond its empirical table. |
| `ltail`, `utail` | Lower- and upper-tail models: `1=linear`, `2=power`, `4=hyperbolic`. |
| `ltpar`, `utpar` | Parameters for the selected lower- and upper-tail models. |
| `nwt` | Number of declustering weights.  Use `0` for equal weighting; otherwise it must equal the observation count for `ivar`. |
| `wt` | Nonnegative per-observation declustering weights used to build the empirical transform.  Ignored when `nwt=0`. |
| `score` | Transform score buffer: **out** for value-to-score and **in** for score-to-value.  Normal scores are Gaussian quantiles; uniform scores are probabilities in `[0,1]`. |
| `vtype` | Null-terminated variogram model name or supported alias, such as `"nug"`, `"sph"`, `"exp"`, `"gau"`, `"pow"`, `"hol"`, `"bsq"`, `"cir"`, or `"lin"`. |
| `nugget` | Discontinuity contributed by this nested structure at nonzero lag. |
| `sill` | Partial sill contributed by this nested structure.  For a cross-variogram it is the signed cross-sill. |
| `a_major` | Major-axis range (or the model's corresponding scale/period parameter), in spatial coordinate units. |
| `a_minor1`, `a_minor2` | First and second minor-axis ranges.  Set equal to `a_major` for an isotropic structure. |
| `azimuth` | Major-axis azimuth in degrees clockwise from north. |
| `dip` | Major-axis dip in degrees, positive downward from horizontal. |
| `plunge` | Rotation about the major axis in degrees. |
| `is_product` | `0` adds the structure to the nested model; nonzero multiplies it with the immediately preceding structure in covariance space.  The first structure cannot be a product member. |
| `ib` | One-based target-block index for a spatially varying variogram. |

### Grid, simulation, search, and gradient arguments

| Argument | Definition |
|---|---|
| `ngrid` | Number of point targets, target centroids, or caller-supplied spatial subnodes, as specified by the function. |
| `nblock` / `nblocks` / `nblock_c` | Number of target blocks.  A `_c` suffix denotes the matching caller-buffer extent. |
| `block_type` | Spatial block representation: `-4` requests Gaussian-quadrature subnodes generated from `coord` centroids and `blocksize`; a positive value uses caller-supplied subnodes grouped by `nblockpnt`. |
| `nblockpnt` | Number of subnodes in each block.  Counts must be positive for caller-supplied blocks and sum to the length of the flattened subnode arrays. |
| `pointweight` | Weight of each flattened block subnode.  Weights are interpreted within their block in the order described by `nblockpnt`. |
| `blocksize` | Physical block extent in each spatial dimension, used by Gaussian quadrature. |
| `rangescale` | Per-target multiplier applied to variogram ranges; use `1.0` for the fitted/global range. |
| `localnugget` | Per-target nugget added locally; use `0.0` for none. |
| `randpath` | Optional **1-based permutation** of `1..nblocks` defining simulation order.  `NULL` requests internal generation. |
| `sample` | Optional caller-provided random draws.  Spatial layout contains every block, variable, and realization; ST supplies the primary variable only.  `NULL` requests internal generation. |
| `coord1`, `coord2` | Endpoints of each gradient pair.  A pair represents `Z(coord1) - Z(coord2)`; ST rows include time last. |
| `ngrad` | Number of gradient pairs.  `0` clears gradient constraints for `ivar`; because the ABI still declares pointers, pass valid dummy storage for arrays with `max(ngrad,1)` extent. |
| `grad_val` | Observed value of `Z(coord1) - Z(coord2)` for each gradient pair. |
| `anis1` | First search anisotropy ratio (horizontal minor/major); `1.0` is isotropic.  `anis1`, `anis2`, `azimuth`, `dip` and `plunge` are used only with `anisotropic_search` and without `varying_vgm`. |
| `anis2` | Second search anisotropy ratio (vertical/major); `1.0` is isotropic. |
| `nmax` | Maximum neighbors per variable, or per sector when `sector_search` is enabled.  A negative value preserves the current setting. |
| `maxdist` | Maximum search distance after configured rotation/scaling, i.e. along the major axis of the search ellipse (each block's own ellipse with `varying_vgm`).  A negative value preserves the current setting. |
| `sector_search` | Boolean flag partitioning candidates into quadrants (2-D) or octants (3-D) and allowing up to `nmax` neighbors from each sector. |

### Solve, result, factor-cache, and weight-store arguments

| Argument | Definition |
|---|---|
| `nthread` | Maximum OpenMP threads for this solve.  `0` leaves selection to the OpenMP runtime. |
| `ncache` | Shared factor-cache slots for this solve: `-1` keeps the object/default setting, `0` disables the cache, and a positive value sets its capacity. |
| `npp` / `npp_out` | Number of observation/gradient equations in the persistent factor; the `_out` form receives it. |
| `p` / `p_out` | Number of unbiasedness/drift augmentation equations in the persistent factor; the `_out` form receives it. |
| `valid_out` | Receives `1` when a reusable persistent factor is valid, otherwise `0` (**out**). |
| `L_out` | Receives the `npp x npp` factor buffer in Fortran matrix order (**out**); its upper triangle is `U` in `K = U' U`. |
| `kinv_out` | Receives `K^-1 F`, shaped `npp x max(1,p)` in Fortran matrix order (**out**). |
| `schur_out` | Receives the `max(1,p) x max(1,p)` Schur-complement factor data in Fortran matrix order (**out**). |
| `matA_out` | Receives the assembled augmented system, `(npp+p) x (npp+p)`, in Fortran matrix order (**out**). |
| `rhsB_out` | Receives the assembled right-hand side, `nvar x (npp+p)`, in Fortran matrix order (**out**). |
| `nmax_out`, `ngroups_out`, `nblock_out` | Receive the three allocated weight-store dimensions (**out**). |
| `nmax_c` | Neighbor-slot extent of a supplied or returned weight buffer. |
| `ngroups_c` | Neighbor-group extent: observation groups, optional simulated-node groups, and optional gradient groups. |
| `order_in` | One-based block processing order stored with imported weights. |
| `nnear_in` / weight `out` | Neighbor count for every group and block.  Getter output and setter input use the same layout. |
| `inear_in` / weight-index `out` | One-based observation or simulated-node indices for each neighbor slot. |
| `weight_in` / weight-data `out` | Kriging weight for every neighbor slot, group, target variable, and block. |
| `var_in` / weight-variance `out` | Conditional covariance matrix for every block. |

### Space-time-only arguments

| Argument | Definition |
|---|---|
| `model` | Global ST covariance construction: `"sum_metric"` or `"product_sum"`. |
| `transform` | Variogram model used for the sum-metric temporal transform. |
| `at` | Global temporal scale/range in observation-time units. |
| `time_nugget` | Nugget jump of the sum-metric temporal transform for nonzero time lag. |
| `time_sill` | Sill multiplier of the sum-metric temporal transform. |
| `k_ps` | Product-sum interaction coefficient; used only by `model="product_sum"`. |
| `at_k` | Range or period parameter for one nested temporal marginal structure, in observation-time units. |
| `sills` | Joint-sill values for an ST variable pair, one per spatial nested structure. |
| `time` | Time coordinate for each ST target centroid, in the same units used by `at`, `at_k`, and `time_at`. |
| `npnts_total` | Total ST block subnodes; it must equal `sum(nblockpnt)`. |
| `blockcoord` | Spatial coordinates of flattened ST block subnodes. |
| `blocktime` | Time coordinate of each flattened ST block subnode. |
| `time_at` | Scale converting time differences to search-distance units; the KD-tree uses `t * time_at`. |

## Error And Diagnostics

### `krige_get_last_error`

```
```c
int krige_get_last_error(char *buffer, int nbuf)
```

Copies the last error message into `buffer` as a null-terminated string.

### `krige_solver_stats`

```c
void krige_solver_stats(int64_t handle, int out[5])
```

Writes counters from the last solve:

```text
out[0] = failed blocks
out[1] = fresh Cholesky factorizations
out[2] = cached Cholesky reuses
out[3] = fresh SSYTRF factorizations
out[4] = cached SSYTRF reuses
```

## Spatial Lifecycle

### `krige_create`

```c
int krige_create(int64_t *handle)
```

Allocates a spatial kriging object.

### `krige_ind_create`

```c
int krige_ind_create(int64_t *handle)
```

Allocates an indicator kriging/SIS object.  Use the returned handle with the
shared `krige_*` setup, solve, and result functions.

### `krige_destroy`

```c
int krige_destroy(int64_t *handle)
```

Finalizes and deallocates a spatial or indicator object and sets `*handle = 0`.

### `krige_initialize`

```c
int krige_initialize(int64_t handle,
    int ndim, int nvar, int ndrift,
    int unbias, int nsim,
    int anisotropic_search, int weight_correction,
    int use_old_weight, int store_weight,
    int cross_validation, int write_mat,
    int neglect_error, int varying_vgm, int std_ck, int verbose,
    int pf_cache,
    const char *weight_file,
    const double bounds[2],
    int seed)
```

Initializes a spatial or indicator object.  Use `unbias=1` for ordinary
kriging and `unbias=0` for simple kriging.  Plain kriging uses `nsim=0`;
SGSIM/SIS uses `nsim > 0`.

### `krige_ind_set_ncat`

```c
int krige_ind_set_ncat(int64_t handle, int ncat)
```

Sets the number of indicator categories after `krige_ind_create` and
`krige_initialize`.  `ncat` must satisfy `1 <= ncat <= nvar`.  If
`ncat < nvar`, the remaining variables are secondary continuous covariates.

## Observations And Transforms

### `krige_set_obs`

```c
int krige_set_obs(int64_t handle,
    int ivar, int nobs, int ndim_c,
    const double *coord,     // [nobs x ndim_c]
    const double *value,     // [nobs]
    const double *variance,  // [nobs]
    double sk_mean)
```

Sets coordinates, values, and measurement-error variance for one variable.
`sk_mean` is only used for simple kriging (`unbias=0`).

### `krige_update_obs_value`

```c
int krige_update_obs_value(int64_t handle,
    int ivar, int nobs,
    const double *value)     // [nobs]
```

Replaces values without rebuilding coordinates or the KD-tree.

### `krige_set_obs_drift`

```c
int krige_set_obs_drift(int64_t handle,
    int ivar, int ndrift_c, int nobs,
    const double *drift)     // [nobs x ndrift_c]
```

Sets external drift values at observation locations.  Call after
`krige_set_obs` for the same source variable.

### `krige_set_nscore`

```c
int krige_set_nscore(int64_t handle,
    int ivar,
    double zmin, double zmax,
    int ltail, int utail,
    double ltpar, double utpar,
    int nwt,
    const double *wt)        // [nwt], ignored when nwt=0
```

Builds a normal-score transform for `ivar` from the current observations and
configures automatic back-transform after solving.

### `krige_set_uscore`

```c
int krige_set_uscore(int64_t handle,
    int ivar,
    double zmin, double zmax,
    int ltail, int utail,
    double ltpar, double utpar,
    int nwt,
    const double *wt)        // [nwt], ignored when nwt=0
```

Builds a uniform-CDF score transform for `ivar`.

Tail codes are `1=linear`, `2=power`, and `4=hyperbolic`.

### `krige_transform_value_to_score`

```c
int krige_transform_value_to_score(int64_t handle,
    int ivar, int n,
    const double *value,     // [n]
    double *score)           // [n]
```

Transforms data values through the active score transform.

### `krige_transform_score_to_value`

```c
int krige_transform_score_to_value(int64_t handle,
    int ivar, int n,
    const double *score,     // [n]
    double *value)           // [n]
```

Back-transforms scores to data values.

## Spatial Variograms

### `krige_reset_vgm`

```c
int krige_reset_vgm(int64_t handle, int ivar, int jvar)
```

Clears nested structures for a variable pair.

### `krige_set_vgm`

```c
int krige_set_vgm(int64_t handle,
    int ivar, int jvar,
    const char *vtype,
    double nugget, double sill,
    double a_major, double a_minor1, double a_minor2,
    double azimuth, double dip, double plunge,
    int is_product)
```

Adds a nested variogram structure.  `is_product=0` adds a structure;
`is_product=1` multiplies it with the preceding structure in covariance space.

### `krige_set_vgm_block`

```c
int krige_set_vgm_block(int64_t handle,
    int ivar, int jvar, int ib,
    const char *vtype,
    double nugget, double sill,
    double a_major, double a_minor1, double a_minor2,
    double azimuth, double dip, double plunge,
    int is_product)
```

Adds a variogram structure for block `ib`.  Requires `varying_vgm=1` and a
previous grid setup.

## Spatial Grid, Simulation, Search, And Gradients

### `krige_set_grid`

```c
int krige_set_grid(int64_t handle,
    int ngrid, int ndim_c,
    const double *coord,        // [ngrid x ndim_c]
    const double *rangescale,   // [ngrid]
    const double *localnugget)  // [ngrid]
```

Sets point-kriging target locations.

### `krige_set_grid_block`

```c
int krige_set_grid_block(int64_t handle,
    int block_type,
    int ngrid, int ndim_c,
    const double *coord,        // [ngrid x ndim_c]
    int nblock,
    const int *nblockpnt,       // [nblock]
    const double *pointweight,  // [sum(nblockpnt)]
    const double *blocksize,    // [nblock x ndim_c]
    const double *rangescale,   // [nblock]
    const double *localnugget)  // [nblock]
```

Sets block-kriging targets.  `block_type=-4` uses Gaussian quadrature
sub-nodes; positive values use caller-supplied sub-nodes.

### `krige_set_grid_cv`

```c
int krige_set_grid_cv(int64_t handle)
```

Configures leave-one-out cross-validation targets from observations.

### `krige_set_grid_drift`

```c
int krige_set_grid_drift(int64_t handle,
    int ivar,
    int ndrift_c, int nblocks,
    const double *drift)        // [nblocks x ndrift_c]
```

Sets drift values at target blocks.  `ivar < 0` broadcasts to all target
variables.

### `krige_set_sim`

```c
int krige_set_sim(int64_t handle,
    int nblocks,
    const int *randpath,        // [nblocks], or NULL
    int nsim_c, int nvar_c,
    const double *sample)       // [nblocks x nvar_c x nsim_c], or NULL
```

Configures spatial SGSIM/SIS random path and samples.  `NULL` pointers let
Fortran generate the data.  Call after grid setup and before search setup.

### `krige_set_grad`

```c
int krige_set_grad(int64_t handle,
    int ivar, int ngrad, int ndim_c,
    const double *coord1,       // [max(ngrad,1) x ndim_c]
    const double *coord2,       // [max(ngrad,1) x ndim_c]
    const double *grad_val,     // [max(ngrad,1)]
    const double *variance,     // [max(ngrad,1)]
    int ndrift_c,
    const double *drift_ext)    // [max(ngrad,1) x max(ndrift_c,1)]
```

Sets gradient observation pairs for variable `ivar`.  Each pair constrains
`Z(coord1) - Z(coord2)`.  Use `ngrad=0` to reset gradient constraints.

### `krige_set_search`

```c
int krige_set_search(int64_t handle,
    int ivar,
    double anis1, double anis2,
    double azimuth, double dip, double plunge,
    int nmax, double maxdist,
    int sector_search)
```

Builds the KD-tree and configures the search neighborhood.  Negative `nmax` or
`maxdist` keeps the existing value.  With both `anisotropic_search` and
`varying_vgm`, the tree holds raw coordinates, each block's ellipse is read from
its variogram at solve time, and the angle and ratio arguments are ignored.

## Solve And Results

The solve and result functions are shared by spatial, indicator, and space-time
objects.  For plain kriging, `krige_get_nsim` returns `0`; pass
`max(1, nsim)` to result getters that require an `nsim_c` extent.

### `krige_prepare`

```c
int krige_prepare(int64_t handle)
```

Pre-allocates result arrays and sets up the block loop.  `krige_solve` calls it
automatically.

### `krige_solve`

```c
int krige_solve(int64_t handle, int nthread, int ncache)
```

Runs the kriging or simulation loop.  `nthread=0` uses the OpenMP default.
`ncache=-1` keeps the object/default cache setting, `0` disables the shared
factor cache for this solve, and positive values set the shared cache slot
count for this solve.

### `krige_get_nblocks`

```c
int krige_get_nblocks(int64_t handle, int *n)
```

Returns the number of target blocks.

### `krige_get_nsim`

```c
int krige_get_nsim(int64_t handle, int *n)
```

Returns configured simulations: `0` for plain kriging, `>0` for simulation.

### `krige_get_block_coord`

```c
int krige_get_block_coord(int64_t handle,
    int ndim_c, int nblocks,
    double *out)               // [nblocks x ndim_c]
```

Copies block centroid coordinates.

### `krige_get_estimate`

```c
int krige_get_estimate(int64_t handle,
    int nsim_c, int nblocks,
    double *out)               // [nblocks x nsim_c]
```

Copies primary-variable estimates.  Use `nsim_c=max(1, krige_get_nsim(...))`.

### `krige_get_estimate_all`

```c
int krige_get_estimate_all(int64_t handle,
    int nblocks, int nvar_c, int nsim_c,
    double *out)               // [nblocks x nvar_c x nsim_c]
```

Copies estimates for all variables and simulations.

### `krige_get_variance`

```c
int krige_get_variance(int64_t handle,
    int nblocks,
    double *out)               // [nblocks]
```

Copies primary-variable kriging variance.

### `krige_get_variance_all`

```c
int krige_get_variance_all(int64_t handle,
    int nblocks, int nvar_c,
    double *out)               // [nblocks x nvar_c x nvar_c]
```

Copies the full conditional covariance matrix for every block.

### `krige_to_str`

```c
int64_t krige_to_str(int64_t handle)
```

Returns a pointer to an object-owned null-terminated summary string.  Do not
free the returned pointer.

## Persistent Factorization Cache

### `krige_get_factor_info`

```c
int krige_get_factor_info(int64_t handle,
    int *npp_out,
    int *p_out,
    int *valid_out)
```

Returns cached factor dimensions and whether the persistent factor is valid.

### `krige_get_factor_matrices`

```c
int krige_get_factor_matrices(int64_t handle,
    int npp, int p,
    double *L_out,             // [npp x npp], Fortran matrix storage
    double *kinv_out,          // [npp x max(1,p)], Fortran matrix storage
    double *schur_out)         // [max(1,p) x max(1,p)], Fortran matrix storage
```

Copies persistent factor matrices.  The upper triangle of `L_out` is the
Cholesky factor `U` such that `K = U' U`.

### `krige_get_factor_system`

```c
int krige_get_factor_system(int64_t handle,
    int npp, int p, int nvar,
    double *matA_out,          // [(npp+p) x (npp+p)], Fortran matrix storage
    double *rhsB_out)          // [nvar x (npp+p)], Fortran matrix storage
```

Copies the assembled system that produced the persistent factor.

## Weight Store

### `krige_free_weight_store`

```c
int krige_free_weight_store(int64_t handle)
```

Frees the in-memory weight store.

### `krige_get_weight_dims`

```c
int krige_get_weight_dims(int64_t handle,
    int *nmax_out,
    int *ngroups_out,
    int *nblock_out)
```

Returns the allocated weight-store dimensions.

### `krige_get_weight_nnear`

```c
int krige_get_weight_nnear(int64_t handle,
    int ngroups_c, int nblock_c,
    int *out)                 // [ngroups_c x nblock_c]
```

Copies neighbor counts.

### `krige_get_weight_inear`

```c
int krige_get_weight_inear(int64_t handle,
    int nmax_c, int ngroups_c, int nblock_c,
    int *out)                 // [nmax_c x ngroups_c x nblock_c]
```

Copies 1-based observation indices for every neighbor slot.

### `krige_get_weight_data`

```c
int krige_get_weight_data(int64_t handle,
    int nmax_c, int ngroups_c, int nvar_c, int nblock_c,
    double *out)              // [nmax_c x ngroups_c x nvar_c x nblock_c]
```

Copies kriging weights.

### `krige_get_weight_var`

```c
int krige_get_weight_var(int64_t handle,
    int nvar_c, int nblock_c,
    double *out)              // [nvar_c x nvar_c x nblock_c]
```

Copies stored kriging variances.

### `krige_set_weights`

```c
int krige_set_weights(int64_t handle,
    int nmax_c, int ngroups_c, int nvar_c, int nblock_c,
    const int *nnear_in,      // [ngroups_c x nblock_c]
    const int *inear_in,      // [nmax_c x ngroups_c x nblock_c]
    const double *weight_in,  // [nmax_c x ngroups_c x nvar_c x nblock_c]
    const int *order_in,      // [nblock_c]
    const double *var_in)     // [nvar_c x nvar_c x nblock_c]
```

Loads precomputed weights and enables weight reuse for the next solve.

## Spatial Thread Queries

### `krige_get_max_threads`

```c
void krige_get_max_threads(int *n)
```

Returns the OpenMP maximum thread count, or `1` when built without OpenMP.

### `krige_get_num_threads`

```c
void krige_get_num_threads(int *n)
```

Returns the OpenMP team size observed inside a parallel region, or `1` when
built without OpenMP.

## Space-Time Lifecycle

Space-time objects use the `krige_st_*` creation and setup functions below.
Shared solve, result, transform, factor, and weight-store operations still use
the unprefixed `krige_*` names (`krige_solve`, `krige_get_estimate`, and so on).

### `krige_st_create`

```c
int krige_st_create(int64_t *handle)
```

Allocates a space-time kriging object.

### `krige_st_destroy`

```c
int krige_st_destroy(int64_t *handle)
```

Finalizes and deallocates a space-time object and sets `*handle = 0`.

### `krige_st_initialize`

```c
int krige_st_initialize(int64_t handle,
    int nvar, int ndrift, int unbias, int nsim,
    int anisotropic_search, int weight_correction,
    int use_old_weight, int store_weight,
    int cross_validation, int write_mat,
    int neglect_error, int verbose,
    const char *weight_file,
    const double bounds[2],
    int seed)
```

Initializes a space-time object.  Spatial dimension is fixed internally at 3;
observation coordinates include a fourth time coordinate.

## Space-Time Observations, Gradients, And Model

### `krige_st_set_obs`

```c
int krige_st_set_obs(int64_t handle,
    int ivar, int nobs, int ndim,
    const double *coord,     // [nobs x (ndim+1)], last column is time
    const double *value,     // [nobs]
    const double *variance,  // [nobs]
    double sk_mean)
```

Sets space-time observations.  `ndim` is the spatial dimension; currently use
`ndim=3`, so `coord` has four values per point: `x,y,z,t`.

### `krige_st_set_grad`

```c
int krige_st_set_grad(int64_t handle,
    int ivar, int ngrad, int ndim,
    const double *coord1,       // [max(ngrad,1) x (ndim+1)]
    const double *coord2,       // [max(ngrad,1) x (ndim+1)]
    const double *grad_val,     // [max(ngrad,1)]
    const double *variance,     // [max(ngrad,1)]
    int ndrift_c,
    const double *drift_ext)    // [max(ngrad,1) x max(ndrift_c,1)]
```

Sets space-time gradient pairs.  Use `ngrad=0` to reset gradients.

### `krige_st_set_st_model`

```c
int krige_st_set_st_model(int64_t handle,
    const char *model,
    const char *transform,
    double at,
    double time_nugget,
    double time_sill,
    double k_ps)
```

Sets the global ST model.  `model` is `"sum_metric"` or `"product_sum"`;
`transform` is a variogram type for the temporal transform.

## Space-Time Variograms

### `krige_st_reset_vgm`

```c
int krige_st_reset_vgm(int64_t handle, int ivar, int jvar)
```

Clears ST variogram structures for a variable pair.

### `krige_st_set_vgm`

```c
int krige_st_set_vgm(int64_t handle,
    int ivar, int jvar,
    const char *vtype,
    double nugget, double sill,
    double a_major, double a_minor1, double a_minor2,
    double azimuth, double dip, double plunge,
    int is_product)
```

Adds a spatial marginal variogram structure to the ST model.

### `krige_st_set_vgm_temporal`

```c
int krige_st_set_vgm_temporal(int64_t handle,
    int ivar, int jvar,
    const char *vtype,
    double nugget,
    double sill,
    double at_k,
    int is_product)
```

Adds a temporal marginal variogram structure.

### `krige_st_set_vgm_joint_sills`

```c
int krige_st_set_vgm_joint_sills(int64_t handle,
    int ivar, int jvar,
    int n,
    const double *sills)       // [n]
```

Sets joint sills for an ST variable pair.

## Space-Time Grid, Simulation, And Search

### `krige_st_set_grid`

```c
int krige_st_set_grid(int64_t handle,
    int ngrid,
    const double *coord,        // [ngrid x 3]
    const double *time,         // [ngrid]
    const double *rangescale,   // [ngrid]
    const double *localnugget)  // [ngrid]
```

Sets point-kriging ST targets with spatial coordinates and time supplied
separately.

### `krige_st_set_grid_block`

```c
int krige_st_set_grid_block(int64_t handle,
    int nblocks,
    const double *coord,        // [nblocks x 3], block centroids
    const double *time,         // [nblocks]
    const int *nblockpnt,       // [nblocks]
    int npnts_total,
    const double *blockcoord,   // [npnts_total x 3], subnodes
    const double *blocktime,    // [npnts_total]
    const double *pointweight,  // [npnts_total]
    const double *rangescale,   // [nblocks]
    const double *localnugget)  // [nblocks]
```

Sets ST block-kriging targets.

### `krige_st_set_grid_drift`

```c
int krige_st_set_grid_drift(int64_t handle,
    int ndrift_c, int nblocks,
    const double *drift)        // [nblocks x ndrift_c]
```

Sets ST grid drift values and broadcasts them to all target variables.

### `krige_st_set_sim`

```c
int krige_st_set_sim(int64_t handle,
    int nblocks,
    const int *randpath,        // [nblocks], or NULL
    int nsim_c,
    const double *sample)       // [nblocks x nsim_c], or NULL
```

Configures ST simulation random path and samples.  `NULL` pointers let Fortran
generate values.  Caller-supplied samples fill the primary variable; additional
variables are zero-filled internally.

### `krige_st_set_search`

```c
int krige_st_set_search(int64_t handle,
    int ivar,
    double time_at,
    double anis1, double anis2,
    double azimuth, double dip, double plunge,
    int nmax,
    double maxdist,
    int sector_search)
```

Builds the ST KD-tree and configures the search neighborhood.  `time_at` scales
time into distance units for the KD-tree.  Negative `nmax` or `maxdist` keeps
the existing value.

## Space-Time Thread Queries

### `krige_st_get_max_threads`

```c
void krige_st_get_max_threads(int *n)
```

Returns the OpenMP maximum thread count, or `1` when built without OpenMP.

### `krige_st_get_num_threads`

```c
void krige_st_get_num_threads(int *n)
```

Returns the OpenMP team size observed inside a parallel region, or `1` when
built without OpenMP.
