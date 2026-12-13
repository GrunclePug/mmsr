# Deterministic PCA

## Layout space and preprocessing

A layout space is identified by `layout_space_id = {model_id, dim}`. A
fitting cohort contains $N \ge 1$ finite vectors of the same layout space
and dimension $m = \text{dim} \ge 1$, in cohort order. Apply a frame only
to vectors with the same layout space ID. A caller that passes bare vectors
to the Rust API is responsible for checking the ID.

Use float64 throughout fitting and projection. Normalize every vector and
then center it using the mean of the normalized fitting cohort.

$$
\hat v_i = \frac{v_i}{\max(\lVert v_i\rVert_2, 10^{-12})}, \qquad
\mu = \frac{1}{N}\sum_i \hat v_i, \qquad
X_{i,:} = (\hat v_i - \mu)^\mathsf{T}.
$$

Zero vectors remain zero during normalization. A scaled norm calculation may
be used to avoid overflow or underflow.

## Decomposition and retained PCs

Let the thin side be $\min(N, m)$ and the long side $\max(N, m)$. When the
thin side is at most $32 + 10 = 42$ or the long side is at most $256$, compute
the exact thin SVD $X = U\Sigma V^\mathsf{T}$ in float64. Otherwise, use a
randomized thin SVD with seed 42 and four power iterations. In both cases, sort
singular values in descending order with their corresponding singular vectors.

The randomized solver uses sketch width $42$.
Fill the $m \times \text{width}$ sketch $\Omega$ in column-major order
with SplitMix64 seeded at 42. For each output word $u$, use
`(u >> 11) * 2^-52 - 1` to obtain a float64 value in $[-1, 1)$.
Form an orthonormal basis $Q = \operatorname{qr}(X\Omega)$ using the thin
Q factor. Each of the four iterations replaces $Q$ with
$\operatorname{qr}(X\,\operatorname{qr}(X^\mathsf{T} Q))$. Take the thin SVD
of $B = Q^\mathsf{T} X$ to obtain approximate singular values and right
singular vectors.

Let $e = \lVert X - QB\rVert_F$. Each true singular value lies in
$[b_j, \sqrt{b_j^2+e^2}]$, with unsampled $b_j$ equal to zero. A frame
retains at most 32 PCs, so accept the sketch as soon as $b_{31}$ clears the
upper bound on the rank threshold defined below. All 32 retained PCs are then
real, whatever the unsampled tail holds. This is the usual case for natural
embeddings, whose cohorts are full rank.

With fewer clear PCs, accept the sketch rank if the last included singular
value clears the upper bound on the threshold and the upper bound on the next
singular value is at or below the lower bound on the threshold. A rank-zero
sketch only needs the second check. If the bounds overlap the threshold, fall
back to the exact thin SVD of $X$.

With singular values indexed from zero, define the numerical rank and number
of retained PCs as follows.

$$
r = \#\{j : \sigma_j > \max(10^{-6}\sigma_0, 10^{-9})\}, \qquad
k_{\mathrm{ret}} = \min(r, 32).
$$

The randomized solver sees only the 42 sampled singular values, so $r$ is
exact below 32 and an estimate between 32 and 42 from there on. The number of
retained PCs does not depend on the difference.

Keep the first $k_{\mathrm{ret}}$ columns of $V$, as an
$m \times k_{\mathrm{ret}}$ matrix. The retained singular values are stored
in the same order. The explained variance ratio of PC $j$ is
$\sigma_j^2/\sum_l \sigma_l^2$. The denominator uses the full cohort
energy $\lVert X\rVert_F^2$, including any discarded or unsampled
components. A rank-zero frame has empty singular-value and variance-ratio
arrays and $m$ empty component rows.

## Sign convention and tied spectra

For each retained column $v$, let $M = \max_i |v_i|$. Pick the smallest
feature index $i$ with $|v_i| \ge M - 10^{-6}$. Flip the column if
$v_i < 0$.

Adjacent singular values belong to a tied block when
$(\sigma_j - \sigma_{j+1})/\max(\sigma_j, 10^{-12}) \le 10^{-4}$.
A tied block may include both PC3 and PC4. Its individual basis vectors can
rotate across fits. Persist the fitted matrix $V$ together with the
layout space ID, mean, rank, retained singular values and variance ratios,
scale, and baseline residual. Reload the saved frame and use its columns
directly for projection.

For well-separated spectra, cross-language fixtures compare every coordinate
within absolute error $<10^{-5}$. For tied spectra, compare explained
variance ratios and the projector $V_B V_B^\mathsf{T}$ of each complete
block $B$, including the full PC3–PC4 block when it crosses the 3D cutoff.
The default three-axis projector can depend on which direction within that
block becomes PC3.

## Projection and scaling

Default 3D PCA selects PCs $[0, 1, 2]$ in zero-based indexing. Let
$V_3$ consist of the first $\min(r,3)$ columns of $V$. Compute
$Z_i = V_3^\mathsf{T}(\hat v_i - \mu)$, padding missing axes with exact
$0.0$. Take the Type 7 quantile $R$ at probability $0.95$ of the
unscaled radii $\lVert Z_i\rVert_2$. Use one isotropic factor for all
coordinates.

$$
s =
\begin{cases}
1.0 & r=0\ \text{or}\ R < 10^{-9}, \\
12.0/R & \text{otherwise}.
\end{cases}
$$

For the Hyndman–Fan Type 7 quantile, sort the radii ascending. Set
$h = (N-1)p$, $j = \lfloor h \rfloor$, $k = \lceil h \rceil$, and
$g = h-j$. The result is $(1-g)x_j + gx_k$, with zero-based indices.
This is NumPy's [`method="linear"`](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html).

To transform a new vector, normalize it and subtract the stored $\mu$.
Select the requested zero-based PC columns and take the dot product with
each, in the requested axis order. Multiply by the stored $s$. Use the
same calculation for fitting-cohort projections. For the default axes, pad
any absent PCs with exact $0.0$. Other selections, such as $[0,2,3]$,
require all three indices to reference retained columns and use the same
stored scale. Per-axis extent normalization is reserved for layouts that
mix heterogeneous axes, such as a text axis paired with a PC.

## Residual drift

For every vector in a nonempty cohort, compute the squared reconstruction
error in the **default** three-PC subspace relative to its centered energy.
Use the stored mean, even when measuring a new cohort. The residual is
independent of axis selection and display scaling.

$$
x_i=\hat v_i-\mu, \qquad
e_i = \frac{\lVert x_i - V_3 V_3^\mathsf{T} x_i\rVert_2^2}
{\max(\lVert x_i\rVert_2^2, 10^{-12})}.
$$

Store the fitting mean $E_{\mathrm{base}} = \operatorname{mean}(e_i)$ as
`fit_baseline_residual`. For rank zero, the projector is zero. On a new
cohort, compute $E_{\mathrm{oos}} = \operatorname{mean}(e_i)$. The default
axes captured $C_{\mathrm{base}} = 1 - E_{\mathrm{base}}$ of the relative
variance at fit time and capture $C_{\mathrm{oos}} = 1 - E_{\mathrm{oos}}$ of
the new cohort. Recommend refitting when more than a quarter of it is lost.

$$
C_{\mathrm{base}} > 10^{-6} \quad\text{and}\quad
C_{\mathrm{oos}} < 0.75\,C_{\mathrm{base}}.
$$

The test is relative because three PCs often capture less than a fifth of a
high-dimensional cohort. With $E_{\mathrm{base}} = 0.80$, the limit is
$E_{\mathrm{oos}} = 0.85$, while a fixed margin of $0.15$ would require the
frame to lose three quarters of what it captured.

## Golden fixtures

The [v1 fixtures](fixtures/v1/pca/) are plain JSON with synthetic inputs
and expected outputs from an exact NumPy float64 thin SVD. PCA cases store
their layout space ID, vectors, and expected fit outputs. The tied cases
store half-open PC index intervals and their expected projector matrices.
The quantile case stores raw samples at three different sizes. The
out-of-sample case stores selected axes and two named cohorts, one below
and one above the refit threshold.

From the repository root, with NumPy available, run the reference generator
with `--check` to verify the committed fixtures. Omit the flag to regenerate
them.

```sh
python docs/fixtures/v1/pca/generate.py --check
```
