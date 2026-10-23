# Notation (from `notation.m`)

Array shapes are as listed (MATLAB's `(i, j)` is NumPy's `[i-1, j-1]`); see `NOTES.md` for
indexing conventions. `NaN` entries in integer index arrays (`E2E`, `N2E`) are `-1` here.
Structures are `types.SimpleNamespace` objects (attribute access, e.g. `msh.xcg`).

```text
DEFINITIONS
-----------
NDIM : number : Number of spatial dimensions
NNODE : number : Number of nodes in mesh
NELEM : number : Number of elements in mesh
NFPE : number : Number of faces per element
NDPE : number : Number of edges per element
NVPE : number : Number of edges per element
NDOF_PER_ELEM : number : Number of degrees of freedom per element
NDOF_PER_FACE : number : Number of degrees of freedom per element face
NNODE_PER_ELEM (also NNPE) : number : Number of nodes per element
NNODE_PER_FACE (also NNPF) : number : Number of nodes per face
NNODE_PER_EDGE (also NNPD) : number : Number of nodes per edge
NDOF : number : Number of global degrees of freedom
PORDER : number : Degree of polynomial completeness
ETYPE : string : Element type ('hcube' or 'simp')
NVAR (also NC) : number : Number of solution components
NQ : number : Number of quadrature nodes per element
NQF : number : Number of quadrature nodes per element face
NPARS : number : Number of parameters (associated with app)
ORDER : number : Order of spatial derivative
NBNDCND : number : Number of boundary condition (associated with app)

MESH
----
MSH : Structure containing NDIM, PORDER, ETYPE, XCG, E2VCG,
  E2BND, E2E, LFCNSP

XCG : Array (NDIM, NNODE) : The position of the nodes in the mesh.
  The (i, j)-entry is the position of node j in the ith dimension. The
  global node numbers are defined by the columns of this matrix, e.g.,
  the node at XCG(:, j) is the jth node of the mesh.

E2VCG : Array (NNODE_PER_ELEM, NELEM): The connectivity of the
  mesh. The (:, e)-entries are the global node numbers of the nodes
  that comprise element e. The local node numbers of each element are
  defined by the rows of this matrix, e.g., E2VCG(i, e) is the
  global node number of the ith local node of element e.

E2BND : Array (NF, NELEM) : Boundary tags for each face of each
  element of the mesh. The (f, e)-entry is the boundary tag of face f of
  element e in the mesh. If the fth face of element e does not lie on the
  domain boundary, E2BND(f, e) == NaN.

E2E : Array (2, NF, NELEM) : The element-to-element connectivity.
  E2E(1, f, e) is the element that is adjacent to face f of element e and
  E2E(2, f, e) is the face of element E2E(1, f, e) that is adjacent to
  face f of element e.

N2E : Array (2^NDIM, NNODE) : The node-to-element connectivity.
  N2E(:, K) are the elements connected to node K.

SGNDIST : struct : Signed distance function structure.
  Fields: FD - Signed distance function
          PARS - Structure of parameters for signed distance function

TRANSF_DATA : struct : Structure containing mesh statistics/information

TRANSFORMATION DATA
-------------------
XC : Array (NDIM, NELEM) : XC(:, e) is the centroid of element e

XCF : Array (NDIM, NF, NELEM) : XCF(:, f, e) is the centroid of face f of
   element e

NF : Array (NDIM, NF, NELEM) : NF(:, f, e) is the outward unit normal of
   face f of element e

VE : Array (1, NELEM) : VE(e) is the volume of element e

VF : Array (NF, NELEM) : VF(f, e) is the volume of face f of element e

DX : Array (NDIM, NELEM) : DX(d, e) is the length of element e in
   dimension d

TV : Array (NVPE, (NDIM+1), NELEM) : Q1 basis and its derivatives
  w.r.t the physical domain evaluated evaluated at the element centroid.
  That is, the Q1 solution U(:, e) = UE(:, j)*TV(j, 1, e) (summation over
  j implied), where U(i, e) is the ith component of the primary variable
  and UE(j) is the jth degree of freedom over the element. For the
  derivative, TV(j, 1+k, e) = dTv(j, 1, e)/dx(k).

TVF : Array (NVPE, (NDIM+1), NFPE, NELEM): Same as TV evaluated at face
  centroid.

ELEMENT GEOMETRY/NODES
----------------------
EVAL_BASIS_VOL and EVAL_BASIS_FACE : functions : Functions that evaluate
   the Q1 basis functions and its derivatives for the reference
   element volume (\Omega_\square) and face (\Omega_\square) respectively 
   at any number of points. Input is an (NDIM, NX) array specifying the 
   points at which to evaluate the basis.

LOCAL FUNCTION SPACE
--------------------
LFCNSP : struct : Information regarding the geometry/nodes of each element.
  Fields: (general)           DESC, GEOM
          (evaluation points) Z, R
          (boundary param)    R2Z
          (basis)             QV, QVF, EVAL_BASIS_VOL, EVAL_BASIS_FACE

ELEMENT GEOMETRY
----------------
GEOM : struct : Information regarding the geometry each an element
  Fields: (general)  ETYPE, PORDER
          (nodes)    ZK, RK
          (geometry) F2N, D2N, V2N (face-, edge-, vertex- to node map)
          (boundary param) EVAL_BNDMAP

ZK : Array (NDIM, NNPE) : Element nodes in reference
   domain \Omega_\square

RK : Array (NDIM-1, NNPF) : Element face nodes in reference
   domain \Gamma_\square

N : Array (NDIM, NFPE) : Unit outward normal for the face of the reference
   element. 

F2N : Array (NNPF, NFPE) : Index array that indicates the nodes that
   comprise each face, i.e., F2N(:, k) are the local node numbers of the
   nodes that lie on face k and, similarly, XK(:, F2N(:, k)) are the
   nodal positions (where XK = XCG(:, E2VCG(:, e))); 
   Note nf (number of faces) for the element is given by
   nf = ndim + 1 for simplex elements.

D2N : Array (NNPD, NDPE) : Index array that indicates the nodes that
   comprise each edge, i.e., D2N(:, k) are the local node numbers of the
   nodes that lie on edge k and, similarly, XK(:, D2N(:, k)) are the
   nodal positions (where XK = XCG(:, E2VCG(:, e)));

V2N : Array (NVPE) : Index array that indicates the nodes that
   comprise the vertices, i.e., V2N(k) is the local node numbers of the
   kth vertex and, similarly, XK(:, V2N(k)) is the nodal positions (where
   XK = XCG(:, E2VCG(:, e))); 

ELEMENT BASIS
-------------
QV : Array (NV, NDIM+1, NQ) : Element volume basis function (defined over the
  reference domain \Omega_\square) and its derivatives with respect 
  to the reference coordinates (Z) evaluated at the quadrature nodes ZQ.
  i.e., QV(i, 1, k) = ith basis function evaluated at ZQ(:, k)
        QV(i, j+1, k) = derivative of ith basis function w.r.t the
        jth reference coordinate evaluated at ZQ(:, k)

R2Z : Array (NDIM, 1+NDIM-1, NQF, NF) : Face coordinate to volume
  coordinate mapping for reference element \Omega_\square and its
  Jacobian at evaluation points, i.e., R2Z(:, 1, :, f) is all evaluation
  nodes for the fth face of the element.

QVF : Array (NV, NDIM+1, NQF, NF) : Element face basis function (defined
  over the reference domain \Gamma_\square) and its derivatives with
  respect to the reference coordinates (R) evaluated at the
  quadrature nodes ZFQ. 
  i.e., QVF(i, 1, k, l) = ith basis function evaluated at R2Z(:, 1, k, l)
                          the kth quadrature node on the lth face.
        QVF(i, j+1, k, l) = derivative of the ith basis function w.r.t the
        jth reference coordinate evaluated at R2Z(:, 1, k, l)
```
