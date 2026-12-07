# Q1 quadrilateral finite elements for the seven diffusion problem families

This document describes the optional Q1 discretization on `cnn-prolongation-bamg-energy-teacher`. The default discretization for the underlying solver is triangular P1. Selecting Q1 changes the shape functions and element integration on the finest grid. The PDE and coefficient fields are the same. Its effect on multigrid convergence and on the relative performance of the neural network must be measured.

## 1. Selecting Q1 and locating the implementation

The BAMG + energy teacher and Weight CNN studies select Q1 quadrilaterals with `"discretization": "q1"` in the configuration file. To run the small BAMG experiment with fixed interpolation connections, use the following command.

```bash
python scripts/run_v6_7_bamg_study.py run \
  --config configs/v6_7_bamg_compact_smoke_q1.json \
  --output artifacts/bamg_compact_smoke_q1
```

The [study guide](../README.md) gives the steps for preparing the source study and the numerical teacher comparison used for CNN training.

The following example assembles a problem directly in Python.

```python
from adaptive_mg.pde import DiffusionCase, assemble_problem

case = DiffusionCase(n=31, epsilon=1e-3, angle_deg=45,
                     pattern="uniform", discretization="q1")
A, b, u_star = assemble_problem(case)
assert A.shape == (31**2, 31**2)
```

Use `make_research_plan(discretization="q1")` to create a research plan for all seven families. The plan, splits and individual cases all record the discretization so that the same matrix can be reconstructed later.

| Implementation | Source |
|---|---|
| Q1 shape functions, Gauss quadrature and vectorized assembly | `src/adaptive_mg/pde.py` |
| Base coefficient fields shared by P1 and Q1 | `diffusion_tensor`, `DiffusionCase` |
| P1 and Q1 assembly for smooth variable coefficients | `src/adaptive_mg/v67/data.py` |
| Seven families, out-of-distribution (OOD) cases, seeds, and matrix and right-hand-side reconstruction | `src/adaptive_mg/v67/research_data.py` |
| Bilinear prolongation weights | `src/adaptive_mg/transfer.py` |

## 2. Continuous problem and weak form

All seven families share one scalar elliptic diffusion equation. Each family specifies a different diffusion tensor field \(K(x,y)\).

\[
\Omega=(0,1)^2,\qquad
-\nabla\cdot(K\nabla u)=f\quad\text{in }\Omega,
\qquad u=0\quad\text{on }\partial\Omega.
\]

Here \(u\) is a scalar and \(K\) is a symmetric positive-definite (SPD) \(2\times2\) tensor. The solver computes a steady diffusion solution. It includes neither the Navier–Stokes equations nor time integration. For example, `channel` denotes a band of material with a high diffusion coefficient.

Multiply the equation by a test function \(v\in H_0^1(\Omega)\) and integrate by parts. Since \(v=0\) on the boundary, the boundary term vanishes and the weak form becomes

\[
\boxed{
\int_\Omega (\nabla v)^T K\nabla u\,d\Omega
=\int_\Omega vf\,d\Omega
\qquad\forall v\in H_0^1(\Omega)
}
\]

The associated symmetric bilinear form is

\[
a(u,v)=\int_\Omega (\nabla v)^T K\nabla u\,d\Omega
\]

Q1 FEM determines the unknown nodal values by imposing this weak equation for all test functions in a finite-dimensional space \(V_h\subset H_0^1(\Omega)\).

## 3. Grid and degrees of freedom

`n` counts the **interior nodes per coordinate direction**. The spacing and grid coordinates are

\[
h=\frac1{n+1},\qquad
(x_i,y_j)=(ih,jh),\quad i,j=0,\ldots,n+1.
\]

The grid contains \((n+2)^2\) nodes and \((n+1)^2\) square cells. Eliminating the prescribed Dirichlet values leaves \(n^2\) unknowns. P1 splits each square into two triangles. Q1 uses the entire square as a single element. Both have the same nodal locations and number of unknowns.

An element occupies

\[
E_{ij}=[ih,(i+1)h]\times[jh,(j+1)h]
\]

and its local vertices are numbered counterclockwise.

| Local node | Global grid indices | Reference coordinates |
|---|---|---|
| 1 | \((i,j)\) | \((0,0)\) |
| 2 | \((i+1,j)\) | \((1,0)\) |
| 3 | \((i+1,j+1)\) | \((1,1)\) |
| 4 | \((i,j+1)\) | \((0,1)\) |

The code assigns interior nodes the zero-based index

\[
I(i,j)=(i-1)n+(j-1),\qquad 1\le i,j\le n
\]

The second coordinate \(j\) varies fastest, as in `meshgrid(..., indexing="ij")` followed by `ravel()`. This indexing convention is independent of which coordinate a plot displays horizontally.

## 4. Q1 shape functions and interpolation inside an element

Let \((\xi,\eta)\) denote coordinates on the reference square \(\widehat E=[0,1]^2\). Its four Q1 shape functions are

\[
\begin{aligned}
N_1&=(1-\xi)(1-\eta),&N_2&=\xi(1-\eta),\\
N_3&=\xi\eta,&N_4&=(1-\xi)\eta.
\end{aligned}
\]

With nodal unknowns \(U_1,\ldots,U_4\) at the vertices, the approximate solution inside the element is

\[
\boxed{u_h|_E(\xi,\eta)=\sum_{a=1}^4 U_aN_a(\xi,\eta)}.
\]

The interpolant has the form \(\alpha+\beta\xi+\gamma\eta+\delta\xi\eta\). The 1 in Q1 denotes degree at most one in each coordinate. The product \(\xi\eta\) has total degree two and belongs to Q1. Q2 would also allow quadratic dependence on either coordinate.

Only at the center do all four weights equal \(N_a(1/2,1/2)=1/4\), giving

\[
u_h(1/2,1/2)=\frac{U_1+U_2+U_3+U_4}{4}.
\]

This average gives the value at one point. Across the element the shape functions vary with position, and the stiffness matrix uses their **gradients**.

For example, \((U_1,U_2,U_3,U_4)=(0,0,1,0)\) gives \(u_h=\xi\eta\). The value at the center is \(1/4\), and the reference gradient is \((\partial_\xi u_h,\partial_\eta u_h)=(\eta,\xi)\). Both the value and the gradient vary across the element.

## 5. Coordinate map, Jacobian and gradients

The implementation uses axis-aligned squares. For a general axis-aligned rectangle the coordinate map and Jacobian are

\[
x=x_0+h_x\xi,\qquad y=y_0+h_y\eta,
\qquad
J=\begin{bmatrix}h_x&0\\0&h_y\end{bmatrix},
\qquad |\det J|=h_xh_y.
\]

In this implementation \(h_x=h_y=h\). The reference gradients are

\[
\begin{array}{c|cc}
a&\partial_\xi N_a&\partial_\eta N_a\\\hline
1&-(1-\eta)&-(1-\xi)\\
2&1-\eta&-\xi\\
3&\eta&\xi\\
4&-\eta&1-\xi
\end{array}
\]

The chain rule gives the gradients in physical coordinates:

\[
\nabla_xN_a=J^{-T}\widehat\nabla N_a
=\begin{bmatrix}
h_x^{-1}\partial_\xi N_a\\h_y^{-1}\partial_\eta N_a
\end{bmatrix}.
\]

The definition of the element stiffness matrix is

\[
\boxed{
A^E_{ab}=\int_0^1\int_0^1
(J^{-T}\widehat\nabla N_a)^T
K(x_0+h_x\xi,y_0+h_y\eta)
(J^{-T}\widehat\nabla N_b)
h_xh_y\,d\xi\,d\eta
}.
\]

On a square, the factor \(1/h\) from each physical gradient cancels the area factor \(h^2\). Thus a two-dimensional constant-coefficient FEM stiffness matrix has no remaining \(h^{-2}\) factor. This scaling matters when comparing the stiffness matrix with a strong-form finite-difference matrix. The FEM right-hand side normally includes an area integral. The manufactured right-hand side used here is \(b=AU_*\), as described in Section 12.

## 6. Element assembly with 2×2 Gauss quadrature

The two Gauss points and their weights on the unit interval are

\[
\xi_- =\frac12\left(1-\frac1{\sqrt3}\right),\qquad
\xi_+ =\frac12\left(1+\frac1{\sqrt3}\right),
\qquad w_-=w_+=\frac12.
\]

Their tensor product yields four points inside the square:

\[
(\xi_-,\xi_-),\ (\xi_+,\xi_-),\
(\xi_+,\xi_+),\ (\xi_-,\xi_+)
\]

Each point has weight \(w_q=1/4\). For each element, the implementation evaluates \(K_q=K(x_q,y_q)\) at the physical coordinates of each point. The discrete element matrix is

\[
\boxed{
\widetilde A^E_{ab}
=\sum_{q=1}^4\frac{h^2}{4}
(\nabla_xN_a(x_q,y_q))^TK_q\nabla_xN_b(x_q,y_q)
=\frac14\sum_{q=1}^4
(\widehat\nabla N_a(\xi_q,\eta_q))^T
K_q\widehat\nabla N_b(\xi_q,\eta_q)
}.
\]

The vectorized implementation evaluates the coefficient at the same reference Gauss point across many elements at once. It computes the sum above. A scalar reference implementation provides an independent assembly path.

For a constant tensor \(K\), the integrand has degree at most two in each coordinate. Two-point Gauss quadrature is exact through degree three in each coordinate, so it integrates the element matrix exactly. For smoothly varying coefficients or a coefficient jump inside an element, the quadrature is generally approximate.

The implementation uses all four points. To see the limitation of one-point reduced integration, consider \(u_h=(\xi-1/2)(\eta-1/2)\). This function has zero gradient at the center even though it is nonzero elsewhere. An energy evaluation at the center alone would miss this mode. The four Gauss points detect it.

## 7. Closed-form element matrix for a constant tensor

\[
K=\begin{bmatrix}k_{xx}&k_{xy}\\k_{xy}&k_{yy}\end{bmatrix}
\]

If the tensor above is constant within a square element, its matrix is

\[
A^E=k_{xx}M_x+k_{yy}M_y+k_{xy}M_{xy},
\]

\[
M_x=\frac16\begin{bmatrix}
2&-2&-1&1\\-2&2&1&-1\\-1&1&2&-2\\1&-1&-2&2
\end{bmatrix},\qquad
M_y=\frac16\begin{bmatrix}
2&1&-1&-2\\1&2&-2&-1\\-1&-2&2&1\\-2&-1&1&2
\end{bmatrix},
\]

\[
M_{xy}=\frac12\begin{bmatrix}
1&0&-1&0\\0&-1&0&1\\-1&0&1&0\\0&1&0&-1
\end{bmatrix}.
\]

The entries of the three matrices are, respectively,
\(\int\partial_\xi N_a\partial_\xi N_b\),
\(\int\partial_\eta N_a\partial_\eta N_b\),
\(\int(\partial_\xi N_a\partial_\eta N_b+
\partial_\eta N_a\partial_\xi N_b)\), with all integrals taken on the reference square. On a rectangle, \(M_x\) is multiplied by \(h_y/h_x\) and \(M_y\) by \(h_x/h_y\). The multiplier on \(M_{xy}\) is one. Both aspect ratios are one on the square grid used here.

For \(K=I\), this simplifies to

\[
\boxed{A^E=\frac16\begin{bmatrix}
4&-1&-2&-1\\-1&4&-1&-2\\-2&-1&4&-1\\-1&-2&-1&4
\end{bmatrix}}.
\]

This single-element matrix is positive semidefinite because the constant mode has zero energy. Assembling the global mesh and imposing homogeneous Dirichlet conditions makes the interior matrix positive definite.

## 8. Diffusion tensors and Gauss-point evaluation for the seven families

Define the common base tensor by

\[
R_\theta=\begin{bmatrix}\cos\theta&-\sin\theta\\
\sin\theta&\cos\theta\end{bmatrix},\qquad
D_{\epsilon,\theta}=R_\theta
\begin{bmatrix}1&0\\0&\epsilon\end{bmatrix}R_\theta^T
\]

Its components are

\[
D_{\epsilon,\theta}=
\begin{bmatrix}
\cos^2\theta+\epsilon\sin^2\theta&(1-\epsilon)\sin\theta\cos\theta\\
(1-\epsilon)\sin\theta\cos\theta&\sin^2\theta+\epsilon\cos^2\theta
\end{bmatrix}.
\]

The eigenvalues are \(1\) and \(\epsilon>0\). For the anisotropic cases considered here, the direction of stronger diffusion is \((\cos\theta,\sin\theta)^T\). Below, \(c>0\) denotes `contrast`. A positive global scale \(s\) multiplies the assembled matrix.

### 8.1 `near_isotropic` — nearly isotropic, constant coefficients

\[
K(x,y)=D_{\epsilon,\theta},\qquad
\epsilon\sim U(0.8,1),\quad c=1.
\]

Every Gauss point in every element has the same tensor, so Gauss assembly agrees with the closed form in Section 7. At \(\epsilon=1\), \(K=I\) for every angle. A random draw generally produces weak anisotropy. The exact Poisson operator occurs at the isotropic limit.

### 8.2 `aligned_anisotropy` — constant anisotropy aligned with the grid

\[
K=D_{\epsilon,\theta},\qquad\theta\in\{0^\circ,90^\circ\},\quad c=1.
\]

At \(\theta=0\), \(K=\operatorname{diag}(1,\epsilon)\). At \(\theta=90^\circ\), \(K=\operatorname{diag}(\epsilon,1)\). For \(\theta=0\), the element matrix is therefore

\[
A^E=M_x+\epsilon M_y.
\]

The continuous strong form is \(-u_{xx}-\epsilon u_{yy}=f\). The two coordinates exchange roles at 90 degrees.

### 8.3 `rotated_anisotropy` — rotated, constant anisotropy

\[
K=D_{\epsilon,\theta},\qquad c=1.
\]

The constant coefficients give the expanded strong form

\[
-k_{xx}u_{xx}-2k_{xy}u_{xy}-k_{yy}u_{yy}=f.
\]

Integrating \(k_{xy}(N_{a,x}N_{b,y}+N_{a,y}N_{b,x})\) in the weak form produces the cross-directional matrix entries. Q1 needs no separate finite-difference formula for \(u_{xy}\).

For example, \(\epsilon=10^{-3},\theta=45^\circ\) gives

\[
K=\begin{bmatrix}0.5005&0.4995\\0.4995&0.5005\end{bmatrix},
\quad
A^E=0.5005(M_x+M_y)+0.4995M_{xy}.
\]

Q1 uses each quadrilateral whole, eliminating the diagonal choice present in P1 triangulation. The orientation of the square grid can still affect the numerical solution.

### 8.4 `local_patch` — a rectangular region of high contrast

Define the patch as

\[
\mathcal P=[x_{\min},x_{\max}]\times[y_{\min},y_{\max}]
\]

The coefficient field is

\[
\boxed{K(x,y)=\begin{cases}
cD_{\epsilon,\theta},&(x,y)\in\mathcal P,\\
I,&(x,y)\notin\mathcal P.
\end{cases}}
\]

Inside the patch, the coefficient is a scaled, rotated anisotropic tensor. Outside, it is \(I\). The eigenvalues inside are \(c,c\epsilon\), so `contrast=c` scales the stronger principal direction by \(c\) relative to the exterior. In the weaker direction the factor is \(c\epsilon\). For example, \(c=100,\epsilon=10^{-3}\) gives interior eigenvalues of 100 and 0.1.

The assembler chooses the tensor according to whether each Gauss point lies inside the patch. Write \(\chi_q=1_{\mathcal P}(x_q,y_q)\). Then

\[
\widetilde A^E_{ab}=\frac14\sum_q
\widehat\nabla N_a(q)^T
\left[I+\chi_q(cD_{\epsilon,\theta}-I)\right]
\widehat\nabla N_b(q).
\]

An element entirely inside the patch has matrix \(cA^E(D)\). An element entirely outside has \(A^E(I)\). When the boundary cuts an element, its Gauss points may see different tensors. In that case the four-point sum need not equal the exact area integral.

### 8.5 `checkerboard` — alternating high-contrast blocks

Let \(m=\texttt{checker_cells}\) be the number of blocks in each direction, and define

\[
p(x)=\min(\lfloor mx\rfloor,m-1),\qquad
q(y)=\min(\lfloor my\rfloor,m-1)
\]

The parity of the sum selects the tensor:

\[
K(x,y)=\begin{cases}
cD_{\epsilon,\theta},&p(x)+q(y)\text{ is even},\\
I,&p(x)+q(y)\text{ is odd}.
\end{cases}
\]

The assembler evaluates the parity at all four Gauss points in each Q1 element. If the block boundaries follow mesh lines, the tensor is constant on each element and quadrature is exact. Otherwise, cut elements use a four-point approximation.

With `checker_cells=4`, the blocks line up with the mesh when the cell count \(n+1\) is a multiple of four. For `checker_cells=3` or `5`, the mesh sizes used in the study generally do not align with the blocks.

### 8.6 `channel` — a diagonal band

\[
\mathcal C=\{(x,y):|y-x|\le w\},\qquad
w=\texttt{channel_width},
\]

\[
K(x,y)=\begin{cases}
cD_{\epsilon,\theta},&(x,y)\in\mathcal C,\\
I,&\text{otherwise}.
\end{cases}
\]

The code uses \(w\) as a threshold on \(|y-x|\). The physical half-width measured perpendicular to \(y=x\) is \(w/\sqrt2\). The band follows the diagonal, while the diffusion tensor angle \(\theta\) is selected independently. The two directions can differ.

At each Gauss point, the implementation tests \(|y_q-x_q|\le w\) and forms the sum from Section 8.4 using the band indicator. Quadrature error can remain in cells cut by \(y-x=\pm w\).

### 8.7 `variable_coefficient` — a smooth positive coefficient

\[
\begin{aligned}
K(x,y)&=a(x,y)D_{\epsilon,\theta},\\
a(x,y)&=\exp\!\left[
\alpha\sin(2\pi\nu x+\phi)\cos(2\pi y-\phi)
\right],\\
\alpha&=\tfrac12\log c.
\end{aligned}
\]

Here \(\nu\) is `frequency` and \(\phi\) is `phase`. The exponential guarantees \(a(x,y)>0\), with

\[
c^{-1/2}\le a(x,y)\le c^{1/2},\qquad
\frac{\max a}{\min a}\le c
\]

The finite domain and the chosen \(\nu,\phi\) may prevent the coefficient from attaining the endpoints. Thus \(c\) is an upper bound on the actual coefficient contrast.

The quadrature approximation to the element matrix is

\[
\widetilde A^E_{ab}=
\frac14\sum_{q=1}^4 a(x_q,y_q)
\widehat\nabla N_a(q)^TD_{\epsilon,\theta}\widehat\nabla N_b(q).
\]

Each Gauss point carries its own coefficient value. The products of shape-function gradients also vary between points, so taking the average coefficient \(\bar a\) first and using \(\bar a A^E(D)\) would generally give a different matrix.

Expanding the strong form gives

\[
-a\,\nabla\cdot(D\nabla u)-(\nabla a)^TD\nabla u=f
\]

The weak-form assembly only needs \(aD\) at the four Gauss points and avoids explicitly differentiating \(a\).

### Default parameter ranges in the research generator

The table gives the ranges in `research_data._specification`. The older `v67.data.dataset` function uses its own sampling ranges, and manually specified cases can use other values.

| Parameter | Default training, validation and final splits |
|---|---|
| Anisotropy, except near-isotropic cases | \(\log_{10}\epsilon\sim U(-3,-1)\) |
| near-isotropic | \(\epsilon\sim U(0.8,1)\) |
| Rotation angle | One of \(15,30,45,60,75^\circ\) |
| Grid-aligned rotation angle | One of \(0,90^\circ\) |
| heterogeneous contrast | \(\log_{10}c\sim U(1,3)\) |
| Patch center | \(U(0.35,0.65)\) in each coordinate |
| Patch half-width in x and y | \(U(0.13,0.24)\) in each direction |
| Number of checkerboard blocks per direction | One of 3, 4, 5 |
| channel threshold \(w\) | \(U(0.06,0.13)\) |
| variable frequency \(\nu\) | \(U(0.7,2.5)\) |
| Phase \(\phi\), geometry phase \(\psi\) | \(U(0,2\pi)\) for each |
| Global matrix scale | \(\log_{10}s\sim U(-0.5,0.5)\) |

The three spatially uniform families set \(c=1\). The generator samples geometry parameters for every case, and each family uses the parameters that enter its coefficient field. Study settings determine the grid sizes and the number of samples per family independently of the Q1 discretization.

## 9. Q1 in out-of-distribution tests

The original OOD protocol in `research_data` applies to Q1. Grid OOD uses a larger grid. Rotation OOD uses angles of \(7.5,22.5,37.5,52.5,67.5,82.5^\circ\). Anisotropy OOD uses \(\log_{10}\epsilon\sim U(-5,-3.1)\), and contrast OOD uses \(\log_{10}c\sim U(3.2,5)\). The aligned family keeps the angles that define it, 0 and 90 degrees.

In this protocol, topology OOD changes the geometry of the coefficient field in the four heterogeneous families. All use the same Q1 shape functions, four-point quadrature and boundary elimination. Let \(\psi=\texttt{geometry_phase}\) and \(d=0.04\sin\psi\).

**Local patch.** The high-contrast region is the union of two ellipses:

\[
\left(\frac{x-0.30-d}{0.20}\right)^2+
\left(\frac{y-0.36}{0.13}\right)^2<1
\quad\text{or}\quad
\left(\frac{x-0.72}{0.12}\right)^2+
\left(\frac{y-0.65-d}{0.23}\right)^2<1.
\]

**Checkerboard.** The blocks are staggered from one row to the next:

\[
r=\lfloor(m+1)y\rfloor,\qquad
t=\left\lfloor mx+\tfrac12(r\bmod2)+\frac\psi{2\pi}\right\rfloor,
\qquad\text{hard}\iff(r+t)\bmod2=0.
\]

**Channel.** With \(g(x)=0.20\sin(2\pi x+\psi)\), the region is the union of two curved bands:

\[
|y-0.32-g(x)|<w
\quad\text{or}\quad
|y-0.74+0.5g(x)|<0.65w.
\]

All three cases use \(cD\) inside the high-contrast region and \(I\) outside. The label “hard” in the checkerboard formula denotes this high-contrast region.

**Variable coefficient.** The coefficient combines different spatial frequencies:

\[
a_{\rm OOD}(x,y)=\exp\!\left[\alpha\left\{
0.65\sin(2\pi\nu x+\phi)\cos(4\pi y)
+0.35\cos(6\pi x-2\pi y+\psi)
\right\}\right],
\qquad K=a_{\rm OOD}D.
\]

The Q1 topology OOD path evaluates these conditions and formulas at the physical Gauss points of each quadrilateral.

## 10. Global assembly, Dirichlet boundaries and positive definiteness

Let \(S_E\) extract the nodal values for element \(E\) from the global interior vector. A row corresponding to a boundary node is zero because its prescribed value is zero. The global matrix is

\[
\boxed{A_h=\sum_E S_E^T\widetilde A^ES_E\in\mathbb R^{n^2\times n^2}}.
\]

The implementation collects element contributions in COO format and converts them to CSR, summing duplicates at each global position. Symmetrizing with \((A+A^T)/2\) removes small asymmetries from floating-point accumulation. No diagonal shift is used to impose positive definiteness.

Partitioning the full system into interior and boundary nodes gives

\[
\begin{bmatrix}A_{II}&A_{IB}\\A_{BI}&A_{BB}\end{bmatrix}
\begin{bmatrix}U_I\\U_B\end{bmatrix}
=\begin{bmatrix}b_I\\b_B\end{bmatrix},\qquad U_B=0
\]

The interior equation therefore reduces to \(A_{II}U_I=b_I\). The implementation assembles only interior rows and columns. Nonzero Dirichlet values would require the right-hand-side correction \(-A_{IB}U_B\), outside the scope of this problem.

The quadrature formula also shows why the interior matrix is SPD. For any interior nodal vector \(V\) and its Q1 function \(v_h\),

\[
V^TA_hV=\sum_E\sum_{q=1}^4\frac{h^2}{4}
\nabla v_h(x_q)^TK(x_q)\nabla v_h(x_q)\ge0.
\]

Each \(K(x_q)\) is SPD and every quadrature weight is positive. Zero energy requires the gradient to vanish at all four points of every element. Its reference components have the form \(\beta+\delta\eta,\gamma+\delta\xi\). Vanishing at two distinct \(\xi\) and two distinct \(\eta\) forces \(\beta=\gamma=\delta=0\). The function is then constant on each element. Continuity makes the constant the same across the connected mesh, and the homogeneous boundary condition forces it to zero. Hence \(V\ne0\) implies \(V^TA_hV>0\).

This argument establishes **positive definiteness of the matrix assembled by quadrature**. Four points can still integrate a discontinuity inaccurately. **Accuracy relative to the continuous PDE** requires a separate check.

## 11. Origin of the nine-point stencil

An interior Q1 node belongs to the four surrounding squares. Across these elements it can couple to itself, its four axial neighbors and its four diagonal neighbors, giving at most nine entries. Some entries may vanish for particular coefficients.

For constant \(K=I\), the interior FEM stiffness stencil is

\[
\boxed{\frac13\begin{bmatrix}
-1&-1&-1\\-1&8&-1\\-1&-1&-1
\end{bmatrix}}.
\]

For a constant tensor \(K=\bigl[\begin{smallmatrix}a&b\\b&c\end{smallmatrix}\bigr]\), the general stencil, with \(x\) horizontal and \(y\) vertical, is

\[
\begin{bmatrix}
-\frac{a+c}{6}+\frac b2&\frac{a-2c}{3}&-\frac{a+c}{6}-\frac b2\\
\frac{-2a+c}{3}&\frac{4(a+c)}3&\frac{-2a+c}{3}\\
-\frac{a+c}{6}-\frac b2&\frac{a-2c}{3}&-\frac{a+c}{6}+\frac b2
\end{bmatrix}.
\]

Some off-diagonal entries can be positive under strong anisotropy. For example, \(a=1,c=10^{-3},b=0\) gives a positive coefficient \((a-2c)/3\) for each vertical neighbor. Positive definiteness alone guarantees neither the M-matrix property, the discrete maximum principle, nor rapid convergence of a point smoother.

On the finest grid the original CNN receives one diagonal-related channel and nine channels for the local 3×3 matrix stencil. These can encode the Q1 connections. On coarser grids, the Galerkin operators and feature extraction follow the existing solver design.

## 12. The discrete manufactured right-hand side

The standard finite-element load vector for a prescribed continuous source is

\[
b_I^{\rm load}=\int_\Omega N_If\,d\Omega
\]

Four-point Q1 quadrature approximates an element contribution by

\[
\widetilde b_a^E=\frac{h^2}{4}\sum_{q=1}^4N_a(q)f(x_q,y_q)
\]

The **original research data generator uses a discrete manufactured right-hand side**. It keeps the same solver comparison protocol with Q1 and defines

\[
\begin{aligned}
U_*(x_i,y_j)
&=\sin(\pi x_i)\sin(\pi y_j)
+\sum_{r=1}^{4}\beta_r
\sin(k_r\pi x_i)\sin(\ell_r\pi y_j),\\
\beta_r&\sim U(-0.3,0.3),\qquad
k_r,\ell_r\in\{1,\ldots,\min(n,12)\},\\
A&=sA_h,\qquad \boxed{b=AU_*}
\end{aligned}
\]

The simpler `assemble_problem` example uses just the first sine mode and omits the four additional modes.

By construction, \(U_*\) is the exact solution of the generated **discrete linear system**. Interpreting it as an analytical solution of the continuous PDE requires specifying a compatible \(f\). In particular, an arbitrary smooth sine field need not have continuous normal flux across a jump in \(K\). Such a field cannot in general serve as an exact solution of an interface problem with an ordinary smooth source.

Using the same coefficient parameters, grid and seed for P1 and Q1 gives the same nodal vector \(U_*\). The matrices \(A\) differ, so each discretization has its own \(b\). The experiment compares solvers on their respective discrete systems at the same target tolerance. To compare continuum discretization errors, prescribe **the same continuous source \(f\)**, assemble the corresponding loads for both element types and compare each solution with an analytical or sufficiently resolved reference solution.

The global scale \(s\in[10^{-0.5},10^{0.5}]\) multiplies both \(A\) and \(b\). The solver receives these scaled values. Only the duplicate and leakage checks use the normalized entries

\[
\operatorname{round}\left(A_{ij}/\max_{kl}|A_{kl}|,11\right)
\]

together with the sparsity pattern to compute a scale-invariant hash. This prevents constant multiples of one matrix from counting as distinct training and evaluation operators. CNN feature normalization serves a different purpose.

## 13. Relation to bilinear prolongation

Uniform refinement gives nested Q1 spaces, \(V_H^{Q1}\subset V_h^{Q1}\). A coarse Q1 function restricted to a fine quadrilateral still has degree at most one in each coordinate. Let \(\Phi_J^H\) be a coarse shape function and \(x_i^h\) a fine node. Then

\[
\boxed{P_{iJ}=\Phi_J^H(x_i^h)}
\]

represents the coarse function exactly in the fine Q1 space. The resulting entries are the bilinear interpolation weights.

- At a coincident coarse node, injection gives weight 1.
- At the midpoint of a coarse edge, each endpoint has weight 1/2.
- At the center of a coarse cell, each of its four vertices has weight 1/4.

Eliminating boundary columns leaves some boundary-adjacent rows with a weight sum below one. The omitted terms would multiply prescribed zero values. Renormalizing those rows to one would change the interpolation operator.

The multigrid hierarchy uses the Galerkin construction

\[
R_\ell=P_\ell^T,\qquad A_{\ell+1}=P_\ell^TA_\ell P_\ell
\]

Q1 changes the assembly of the finest matrix \(A_0\). All coarse operators are formed algebraically from the preceding level. The existing bilinear, energy-minimizing (EM) and learned choices of \(P_\ell\) operate on this matrix as selected by the configuration.

For nested finite-element spaces with exactly integrated identical bilinear forms, the Galerkin matrix built by natural interpolation equals the directly assembled coarse FEM matrix. For variable or discontinuous \(K\), applying 2×2 quadrature on each fine cell and applying it independently on the coarse cell samples different points. **A directly reassembled coarse Q1 matrix can therefore differ from the Galerkin matrix.** This implementation uses the Galerkin matrix.

When EM or the network adjusts the weights of \(P\), the coarse correction space can differ from the natural coarse Q1 space. If \(A\) is SPD and \(P\) has full column rank, then for every nonzero \(z\), \(z^TP^TAPz=(Pz)^TA(Pz)>0\). The Galerkin coarse matrix is therefore SPD.

## 14. Accuracy and limitations

Q1 samples the tensor field at four Gauss points. It does not subdivide elements along coefficient jumps for interface or cut-cell integration. Three errors matter when interpreting a result.

1. **Approximation error** measures how closely the Q1 space can represent the continuous solution.
2. **Quadrature error** measures how closely the four-point sum approximates the exact weak-form integral.
3. **Algebraic error** measures how closely the MG iterate solves the assembled system \(AU=b\).

With \(b=AU_*\), comparison with \(U_*\) measures the third error directly, and the residual tolerance controls the algebraic stopping criterion. A small residual and \(U\approx U_*\) alone do not establish small approximation or quadrature errors. Increasing the number of quadrature points does not enrich the Q1 basis to represent a gradient jump inside a cut element.

For this study Q1 provides a finite-element space consistent with bilinear interpolation and removes the choice of a triangulation diagonal. It also makes it possible to compare generalization across discretizations with the same structured-grid CNN inputs. Assessing the effect on elapsed time requires measuring matrix nonzeros, smoother cost, hierarchy setup cost and cycles to convergence.
