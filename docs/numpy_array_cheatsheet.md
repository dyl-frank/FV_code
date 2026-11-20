# NumPy Array Shape & Formatting Cheat Sheet

`import numpy as np`

Shapes are written `(rows, cols)` or `(n0, n1, n2, ...)`. Example array used below:

```python
a = np.arange(12)            # shape (12,)
A = a.reshape(3, 4)          # shape (3, 4)
```

---

## 1. Inspecting arrays

| Expression | Meaning |
|---|---|
| `A.shape` | tuple of dimensions, `(3, 4)` |
| `A.ndim` | number of axes, `2` |
| `A.size` | total number of elements, `12` |
| `A.dtype` | element type |
| `A.strides` | bytes to step along each axis |
| `A.itemsize` | bytes per element |
| `A.flags` | `C_CONTIGUOUS`, `F_CONTIGUOUS`, `OWNDATA`, ... |
| `A.base` | the array whose memory this one views (`None` if it owns data) |
| `np.shape(x)` | works on lists too |

---

## 2. Reshaping

```python
A.reshape(3, 4)        # new shape, same data
A.reshape((3, 4))      # tuple form is equivalent
A.reshape(-1, 4)       # -1 = infer this dimension -> (3, 4)
A.reshape(2, -1)       # -> (2, 6)
A.reshape(-1)          # -> (12,)   (flatten, view if possible)
np.reshape(A, (4, 3))  # function form
A.shape = (4, 3)       # in-place, raises if a copy would be needed
```

- Total size must be preserved: `prod(new_shape) == A.size`.
- Only one `-1` allowed.
- Returns a **view** when possible, otherwise a **copy**.

### Memory order
```python
A.reshape(4, 3, order='C')   # row-major (last index fastest)  [default]
A.reshape(4, 3, order='F')   # column-major (first index fastest, Fortran/MATLAB)
A.reshape(4, 3, order='A')   # 'F' if A is F-contiguous, else 'C'
```

`order` controls how elements are *read* and *placed*, so `order='F'` gives different results from `'C'`:

```python
np.arange(6).reshape(2, 3)            # [[0 1 2],[3 4 5]]
np.arange(6).reshape(2, 3, order='F') # [[0 2 4],[1 3 5]]
```

---

## 3. Flattening: `ravel` vs `flatten` vs `reshape(-1)` vs `flat`

| Call | Returns | Copy? |
|---|---|---|
| `A.ravel()` | 1-D | **view** if contiguous, else copy |
| `A.reshape(-1)` | 1-D | view if possible, else copy |
| `A.flatten()` | 1-D | **always a copy** |
| `A.flat` | 1-D *iterator* (indexable/assignable) | n/a |
| `np.ravel(A)` | function form of `ravel` | same as method |
| `A.ravel(order='F')` | column-major flatten | |

```python
A.ravel()[0] = 99     # may modify A (view)
A.flatten()[0] = 99   # never modifies A (copy)
A.flat[5] = 7         # assigns into A through the iterator
```

Rule of thumb: use `ravel()`/`reshape(-1)` for speed, `flatten()` when you need guaranteed independence.

---

## 4. Adding / removing axes

```python
a.shape                      # (12,)

a[np.newaxis, :]             # (1, 12)   row vector
a[:, np.newaxis]             # (12, 1)   column vector
a[None, :]                   # same as np.newaxis (None is an alias)
a[..., None]                 # add trailing axis -> (12, 1)
np.expand_dims(a, axis=0)    # (1, 12)
np.expand_dims(a, axis=(0, 2))   # multiple axes -> (1, 12, 1)

np.squeeze(B)                # drop ALL axes of length 1
np.squeeze(B, axis=0)        # drop one specific length-1 axis (error if not 1)
```

Handy for broadcasting: `x[:, None] - x[None, :]` gives pairwise differences, shape `(N, N)`.

`...` (Ellipsis) means "all remaining axes": `U[..., 0]` is the first component of the last axis regardless of ndim.

---

## 5. Swapping / permuting axes (views, no data copy)

```python
A.T                              # reverse all axes (transpose)
np.transpose(A)                  # same
np.transpose(U, (2, 0, 1))       # explicit permutation of axes
U.transpose(2, 0, 1)             # method form
np.swapaxes(U, 0, 2)             # swap two axes
np.moveaxis(U, 0, -1)            # move axis 0 to the end
np.moveaxis(U, [0, 1], [-1, -2]) # move several
np.rollaxis(U, 2)                # legacy; prefer moveaxis
```

After a transpose the array is usually **non-contiguous**, so a later `ravel()`/`reshape()` may copy. Use `np.ascontiguousarray(X)` to force C order.

---

## 6. Broadcasting

### Rules
Compare shapes from the **trailing** axis backwards. Two dimensions are compatible if they are **equal** or **one of them is 1** (or missing). Missing leading dims are treated as 1.

```
(3, 4) + (4,)     -> (3, 4)     OK  (4,) acts like (1, 4)
(3, 4) + (3,)     -> ERROR      (3,) acts like (1, 3); 4 != 3
(3, 4) + (3, 1)   -> (3, 4)     OK
(3, 1) + (1, 4)   -> (3, 4)     OK  (outer-sum style)
(5, 1, 4) + (3, 1)-> (5, 3, 4)  OK
```

Fix a failing `(3, 4) + (3,)` with `v[:, None]` (shape `(3, 1)`).

### Explicit broadcast functions
```python
np.broadcast_to(a, (3, 12))        # read-only VIEW, no copy; a must be broadcast-compatible
np.broadcast_arrays(x, y)          # list of arrays all broadcast to a common shape (views)
np.broadcast_shapes((3, 1), (1, 4))# -> (3, 4), just the shape, no arrays needed
np.broadcast(x, y).shape           # broadcast object; .shape, .nd, iterable
```

- `broadcast_to` result is **read-only** (several elements share memory). Use `.copy()` to get a writable array:
  ```python
  B = np.broadcast_to(a, (3, 12)).copy()
  ```
- `broadcast_to` only *prepends/expands* dims; it will not insert a trailing axis for you:
  ```python
  v = np.arange(3)
  np.broadcast_to(v, (3, 4))            # ERROR (needs (3,1))
  np.broadcast_to(v[:, None], (3, 4))   # OK
  ```

---

## 7. Repeating / tiling (these **copy**)

```python
np.repeat(a, 3)               # [0 0 0 1 1 1 ...]   each element repeated
np.repeat(A, 2, axis=0)       # repeat rows
np.repeat(A, [1, 2, 3], axis=0)   # per-row repeat counts
np.tile(a, 3)                 # [0 1 2 ... 0 1 2 ...] whole array repeated
np.tile(A, (2, 3))            # tile 2x down, 3x across
```

Prefer `broadcast_to` over `tile`/`repeat` when you do not need a writable copy.

---

## 8. Stacking & concatenating

```python
np.concatenate([A, B], axis=0)   # join along an existing axis
np.stack([A, B], axis=0)         # join along a NEW axis -> shape (2, *A.shape)
np.stack([A, B], axis=-1)        # new last axis
np.vstack([A, B])                # = concatenate axis 0 (promotes 1-D to rows)
np.hstack([A, B])                # = concatenate axis 1 (axis 0 for 1-D)
np.dstack([A, B])                # along 3rd axis
np.column_stack([x, y])          # 1-D arrays become columns -> (N, 2)
np.r_[a, b]                      # concatenate, handy shorthand
np.c_[x, y]                      # column stack shorthand
np.append(a, b)                  # flattens unless axis given (slow; avoid in loops)
```

### Splitting
```python
np.split(A, 3, axis=0)           # equal pieces (must divide evenly)
np.array_split(A, 5, axis=0)     # unequal ok
np.hsplit(A, 2); np.vsplit(A, 3)
np.split(a, [2, 5])              # split at indices -> a[:2], a[2:5], a[5:]
```

---

## 9. Building arrays of a given shape

```python
np.zeros((3, 4));  np.ones((3, 4));  np.empty((3, 4))
np.full((3, 4), 7.0)
np.zeros_like(A);  np.ones_like(A);  np.full_like(A, 5)   # copy shape+dtype
np.eye(3);  np.identity(3);  np.diag([1, 2, 3])
np.arange(0, 1, 0.1)                 # step-based (endpoint excluded)
np.linspace(0, 1, 11)                # count-based (endpoint included)
np.linspace(0, 1, 11, endpoint=False)
np.logspace(0, 3, 4)                 # 1, 10, 100, 1000
```

### Grids (common in FV/CFD)
```python
x = np.linspace(0, 1, nx)
y = np.linspace(0, 1, ny)

X, Y = np.meshgrid(x, y)                  # default indexing='xy' -> shape (ny, nx)
X, Y = np.meshgrid(x, y, indexing='ij')   # shape (nx, ny); X[i, j] = x[i]  (matrix style)
X, Y = np.meshgrid(x, y, sparse=True)     # shapes (1, nx) and (ny, 1); broadcasts, saves memory

np.mgrid[0:nx, 0:ny]                      # dense index grids, shape (2, nx, ny)
np.ogrid[0:nx, 0:ny]                      # open (broadcastable) grids
np.indices((nx, ny))                      # same as mgrid for integer grids
```

> `'xy'` vs `'ij'` is a classic bug source: `'xy'` puts `y` on axis 0. Match it to how your solution array `U[i, j]` is indexed.

---

## 10. Indexing & slicing that affect shape

```python
A[0]            # row 0, shape (4,)         (view)
A[0:1]          # row 0, shape (1, 4)       (view, keeps the axis)
A[:, 0]         # column 0, shape (3,)      (view)
A[:, 0:1]       # column 0, shape (3, 1)    (view)
A[:, [0]]       # fancy index, shape (3, 1) (COPY)
A[1:-1, 1:-1]   # interior (strip ghost cells) (view)
A[::2]          # every other row (view)
A[::-1]         # reversed (view)
A[A > 5]        # boolean mask -> 1-D (COPY)
A[[0, 2], :]    # integer-array (fancy) indexing (COPY)
np.take(A, idx, axis=1)
np.where(A > 5, A, 0)           # elementwise select, same shape
np.ix_([0, 2], [1, 3])          # open mesh for fancy indexing sub-blocks
```

Slices are **views**; boolean and integer-array indexing produce **copies**.

---

## 11. Views vs copies

```python
np.shares_memory(a, b)      # exact check
np.may_share_memory(a, b)   # fast, bounds-based check
b = a.view()                # new array object, same data
b = a.copy()                # independent data
b = np.array(a)             # copy (default copy=True)
b = np.asarray(a)           # no copy if already an ndarray of right dtype
np.ascontiguousarray(a)     # C-contiguous (copies only if needed)
np.asfortranarray(a)        # F-contiguous
```

Generally views: `reshape` (when possible), `ravel` (when possible), slicing, `T`, `transpose`, `swapaxes`, `moveaxis`, `squeeze`, `expand_dims`, `newaxis`, `broadcast_to`.
Generally copies: `flatten`, `repeat`, `tile`, `concatenate`/`stack`, fancy/boolean indexing, `astype`.

---

## 12. Changing dtype / casting

```python
A.astype(np.float64)               # copy with new dtype
A.astype(np.float32, copy=False)   # skip copy if dtype already matches
A.view(np.int64)                   # REINTERPRET bytes (not convert!)
np.asarray(A, dtype=float)
```

---

## 13. Reductions that keep or drop axes

```python
A.sum(axis=0)                  # (4,)   collapse rows
A.sum(axis=1)                  # (3,)   collapse columns
A.sum(axis=1, keepdims=True)   # (3, 1) stays broadcastable against A
A.max(axis=(0, 1))             # several axes at once
A / A.sum(axis=1, keepdims=True)   # row-normalize with no manual reshape
```

`keepdims=True` is the cleanest way to avoid shape mismatches.

---

## 14. Elementwise ops, ufunc tricks, einsum

```python
np.add.outer(x, y)             # (len x, len y) outer sum
np.multiply.outer(x, y)        # outer product
np.subtract.outer(x, x)        # pairwise differences
np.diff(a, axis=0)             # a[1:] - a[:-1], size n-1 along axis
np.gradient(a, dx, axis=0)     # centered differences, same shape
np.roll(a, 1, axis=0)          # periodic shift (useful for periodic BCs)
np.pad(A, 1, mode='edge')      # add ghost cells: 'edge', 'constant', 'wrap', 'reflect'
np.pad(A, ((2, 2), (0, 0)), mode='constant', constant_values=0)

np.einsum('ij,jk->ik', A, B)   # matrix multiply
np.einsum('ij->ji', A)         # transpose
np.einsum('ii->i', A)          # diagonal
np.einsum('ijk,k->ij', U, w)   # weighted sum over last axis
A @ B;  np.dot(A, B);  np.matmul(A, B)   # matmul broadcasts over leading dims
```

### Ghost cells / padding in FV codes
```python
U_g = np.pad(U, ((ng, ng), (0, 0)), mode='edge')       # outflow BC (zero-gradient)
U_g = np.pad(U, ((ng, ng), (0, 0)), mode='wrap')       # periodic BC
U_g = np.pad(U, ((ng, ng), (0, 0)), mode='reflect')    # symmetric/reflecting-like
interior = U_g[ng:-ng]
```

---

## 15. Sorting, uniqueness, searching (shape effects)

```python
np.sort(A, axis=1)         # sorted copy along axis
A.sort(axis=1)             # in-place
np.argsort(a)              # indices that sort
np.argmax(A, axis=0)       # index of max along axis; no axis -> index into flattened
np.unravel_index(np.argmax(A), A.shape)   # flat index -> (i, j)
np.ravel_multi_index((i, j), A.shape)     # (i, j) -> flat index
np.unique(a, return_counts=True)
np.searchsorted(sorted_a, v)
np.nonzero(A)  # tuple of index arrays; np.argwhere(A) -> (N, ndim)
```

---

## 16. Printing / string formatting

### Global print options
```python
np.set_printoptions(precision=4, suppress=True)   # 4 decimals, no sci notation for small
np.set_printoptions(linewidth=120)                # wider lines
np.set_printoptions(threshold=np.inf)             # never summarize with "..."
np.set_printoptions(edgeitems=5)                  # how many items shown at each edge when summarized
np.set_printoptions(formatter={'float': '{:8.3f}'.format})
np.set_printoptions(sign=' ')                     # pad positive numbers with space
np.get_printoptions()                             # inspect
np.set_printoptions(**saved)                      # restore
```

Temporary override:
```python
with np.printoptions(precision=2, suppress=True):
    print(A)
```

Defaults restore with `np.set_printoptions(edgeitems=3, infstr='inf', linewidth=75, nanstr='nan', precision=8, suppress=False, threshold=1000)`.

### Converting to strings
```python
np.array2string(A, precision=3, separator=', ', suppress_small=True)
np.array_repr(A)         # "array([[...]])" form
np.array_str(A)          # str() form
str(A);  repr(A)
A.tolist()               # nested Python lists (native floats/ints)
A.item()                 # scalar from size-1 array
float(A[0, 0])           # native Python float
f"{A[0, 0]:.3f}"         # format a single element
```

Formatting every element yourself:
```python
print(np.array2string(A, formatter={'float_kind': lambda v: f"{v:10.4e}"}))
print("\n".join(" ".join(f"{v:8.3f}" for v in row) for row in A))
```

### Making numbers readable
```python
np.round(A, 3);   A.round(3)        # round values (still floats; repr may still show noise)
np.around(A, 3)
np.floor(A); np.ceil(A); np.trunc(A); np.rint(A)
np.isclose(a, b, rtol=1e-5, atol=1e-8)
np.allclose(a, b)
np.nan_to_num(A, nan=0.0, posinf=1e30, neginf=-1e30)
```

---

## 17. Saving & loading

```python
np.save('u.npy', A);              A = np.load('u.npy')              # binary, preserves dtype/shape
np.savez('data.npz', u=U, x=x);   d = np.load('data.npz'); d['u']   # several arrays
np.savez_compressed('data.npz', u=U)
np.savetxt('u.csv', A, delimiter=',', header='cols...', fmt='%.6e')
np.savetxt('u.txt', A, fmt='%10.4f')
A = np.loadtxt('u.csv', delimiter=',', skiprows=1)
A = np.genfromtxt('u.csv', delimiter=',', names=True)   # handles missing values / headers
A.tofile('u.bin');  A = np.fromfile('u.bin', dtype=np.float64).reshape(nx, ny)
```

`tofile`/`fromfile` lose shape and dtype: you must reshape and set dtype yourself.

---

## 18. Common gotchas

1. **`(N,)` is not `(N, 1)`.** `a - a.T` does nothing useful for 1-D `a`; use `a[:, None] - a[None, :]`.
2. **`reshape` may return a view**; writing to it modifies the original. Use `.copy()` if you want independence.
3. **`broadcast_to` is read-only.** Writing raises `ValueError: assignment destination is read-only`.
4. **`ravel` after `.T`** often copies (non-contiguous) so assignments through it won't hit the original.
5. **`meshgrid` default is `'xy'`**, which swaps the first two axes vs. `'ij'`.
6. **`A[idx]` with a list/array is a copy**; `A[a:b]` is a view.
7. **`np.append` / `np.concatenate` in a loop** is O(n^2); preallocate with `np.empty` and fill, or collect in a list and stack once.
8. **Integer dtype surprises**: `np.arange(5) / 2` is float, but `np.arange(5)[0] = 1.5` truncates to `1`. Allocate with `dtype=float`.
9. **`-1` in reshape** can hide bugs: reshape to explicit sizes when you know them so mismatches error loudly.
10. **`keepdims=True`** avoids most "operands could not be broadcast together" errors after reductions.
11. **`squeeze()` with no axis** can remove a dimension you wanted (e.g. a grid with `nx=1`); pass `axis=`.
12. **In-place ops with broadcasting** (`A += v`) require the result shape to equal `A.shape`; `v += A` fails if `v` is smaller.

---

## 19. Quick decision table

| I want to... | Use |
|---|---|
| Flatten, don't care about copy | `A.ravel()` |
| Flatten, need independent data | `A.flatten()` |
| Change shape, keep data | `A.reshape(...)` |
| Make a column vector from 1-D | `a[:, None]` / `a.reshape(-1, 1)` |
| Virtual copies along a new/size-1 axis | `np.broadcast_to` |
| Real writable repeated copies | `np.tile` / `np.repeat` / `broadcast_to(...).copy()` |
| Combine arrays along a new axis | `np.stack` |
| Combine arrays along an existing axis | `np.concatenate` |
| Reorder axes | `np.transpose` / `np.moveaxis` |
| 2-D coordinate grids | `np.meshgrid(..., indexing='ij')` |
| Add ghost cells | `np.pad` |
| Reduction that stays broadcastable | `keepdims=True` |
| Pretty-print an array | `np.set_printoptions` / `np.printoptions` |
| Flat index <-> (i, j) | `np.ravel_multi_index` / `np.unravel_index` |
