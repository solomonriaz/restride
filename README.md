# restride

**Same numbers, same answer.** Finds tensor operators whose results depend on how a tensor is laid out in memory. For your
own kernels, and for PyTorch's.

```python
>>> x = torch.tensor([3., 1., 2.])
>>> torch.median(x.expand(2, 3), 0).values        # the median of two identical copies
tensor([1., 1., 0.])                              # there is no 0 in the input
```

A tensor is a window onto a flat piece of memory. Transposing, slicing with a step, expanding or unfolding changes the
window and leaves the numbers where they are, so every kernel has to follow strides and offsets. When one does not, it
reads its neighbours, writes next to its target, or returns plausible nonsense. It rarely raises.

`restride` uses the operator itself as the reference. It puts the same numbers into memory in different ways and
compares the results with those for a plain copy. No second device or library is needed, and it does not have to know
what the right answer is, only that there is one.

## Checking your own kernels

If you write operators in C++, CUDA, Metal or Triton, this is a test to have:

```bash
pip install git+https://github.com/solomonriaz/restride
```

```python
import restride


def test_my_softmax():
    restride.check(my_extension.softmax, torch.randn(4, 8), -1, grad=True, out=True)
```

You pass ordinary tensors. If the result, the gradient, or anything around a tensor depends on the layout, the test fails with
the smallest example it can find. This is what it says about [a softmax that forgets strides](examples/forgets_strides.py):

<!-- example -->
```
AssertionError(f"{name} {f.kind} (layout: {odd}): {f.detail}\n\n{script(f, name)}")
AssertionError: softmax reads out of bounds (layout: gaps): the result depends on what lies around the tensor

import torch

plain = lambda t: t.clone(memory_format=torch.contiguous_format)

x = torch.tensor([1.0, 1234.0, 1234.0, 2.0, 1234.0, 1234.0, 1234.0, 1234.0, 1234.0, 1234.0]).as_strided((1, 2), (2, 3), 0)

print(softmax(x, -1))
print(softmax(plain(x), -1))  # same numbers, contiguous
```
<!-- /example -->

## What it finds in PyTorch

`restride hunt` goes through PyTorch's own catalogue of operators, with the sample inputs that come with it and variations of
them. These are errors in 2.16.0 that give no error message. Each has a script in [`findings/`](findings) that shows it with ordinary
code, and `python findings/check.py` tells you which of them your version has.

| | what happens | reported? |
|---|---|---|
| [`stack`, `cat`](findings/stack_out_row.py) with `out=` | one vector into part of a row, seen as a column: nothing is written | [#210493](https://github.com/pytorch/pytorch/issues/210493), filed with this tool |
| [`cov`](findings/cov_overwrites_input.py) with weights | overwrites its input with zeros if there is a single observation | [#210494](https://github.com/pytorch/pytorch/issues/210494), filed with this tool |
| [`conv3d`](findings/conv3d_grouped.py) on the CPU, grouped | wrong by more than 100% for channels-last input and weights that were a 2-D channels-last kernel with a dimension added (builds with oneDNN) | [#210495](https://github.com/pytorch/pytorch/issues/210495), filed with this tool |
| [`scaled_dot_product_attention`](findings/attention_window_query.py) on the CPU | wrong if the queries are sliding windows (`unfold`) over a series, and keys and values are not | [#210496](https://github.com/pytorch/pytorch/issues/210496), filed with this tool |
| [`select_scatter`, `slice_scatter`, `diagonal_scatter`](findings/scatter_into_windows.py) | on sliding windows, replacing one element changes others | [#210497](https://github.com/pytorch/pytorch/issues/210497), filed with this tool |
| [`index_copy_`](findings/mps_index_copy_single.py) on Apple GPUs | a write through a one-element view with a step is lost | [#210498](https://github.com/pytorch/pytorch/issues/210498), filed with this tool |
| [`avg_pool3d`](findings/avg_pool3d_out.py) with `out=` | scrambled in a transposed buffer | [#84577](https://github.com/pytorch/pytorch/issues/84577), closed in 2022, still wrong |
| [`triu`, `tril`](findings/triu_out_batch.py) with `out=` | writes out of bounds if the batch dimensions of the buffer are swapped; can crash Python | [#200542](https://github.com/pytorch/pytorch/issues/200542), fix open |
| [`lu_solve`](findings/lu_solve_unit_batch.py) | reads the wrong factors after `[:, None]` | [#200599](https://github.com/pytorch/pytorch/issues/200599) |
| [`median`, `nanmedian`](findings/median_expanded.py) | read past an expanded tensor | [#205063](https://github.com/pytorch/pytorch/issues/205063), fix open |
| [`matmul`](findings/matmul_out_column.py), `linear` with `out=` | vector @ matrix into a table's column overwrites its first row | [#206219](https://github.com/pytorch/pytorch/issues/206219), fixed on 18 December |
| [`narrow_copy`](findings/narrow_copy_out.py) with `out=` | scrambled in a transposed buffer | [#206423](https://github.com/pytorch/pytorch/issues/206423) |
| [`batch_norm`](findings/batch_norm_backward.py), backward | wrong gradients for some images of width 1 | [#208365](https://github.com/pytorch/pytorch/issues/208365), [#209309](https://github.com/pytorch/pytorch/issues/209309) |
| [`gelu`](findings/gelu_out.py) with `out=` | nothing is written to a transposed buffer (builds with oneDNN) | [#209458](https://github.com/pytorch/pytorch/issues/209458) |

The six marked "filed with this tool" had no report that a search of PyTorch's issues and pull requests on 20 December 2026 could find.
In the nightly build of that day, all but `matmul` are still there.
PyTorch's developers are after the same kind of bug, see for example this
[stack of seven fixes](https://github.com/pytorch/pytorch/pull/203893).

Their own test suite runs every operator on non-contiguous inputs and into non-contiguous buffers, with one layout: every other
element. That layout does show the errors in `matmul`, `linear`, `avg_pool3d` and `narrow_copy`, and in 2.16 the test is marked
as an expected failure for exactly those
([1](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/testing/_internal/common_methods_invocations.py#L14956-L14957),
[2](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/testing/_internal/common_methods_invocations.py#L17290-L17291),
[3](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/testing/_internal/common_methods_invocations.py#L16034-L16035),
[4](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/testing/_internal/common_methods_invocations.py#L18317-L18318)). For `gelu`
it is skipped. The others need other layouts or other shapes to show.

## What it misses

Finding bugs says little about how many are left. So here is an answer key that `restride` had no part in: layout bugs that
other people reported between March and December 2026 and that exist in PyTorch 2.16.0 on an M4 Mac.
[`validation/reported.py`](validation/reported.py) has the searches, the rules and a demonstration of each.

<!-- recall -->
* **Told the operator and given ordinary arguments of the right shape, `restride.check` finds 18 of 18.** It is not told which layout causes the trouble.
* **On its own, a hunt finds 9 of the 11 that concern an operator in PyTorch's catalogue.** The first version found 5, which is why hunts now make up shapes. The list was used for that improvement, so expect less on the next one.

<details><summary>The 18 bugs</summary>

| reported | | hunt | check |
|---|---|---|---|
| [#192609](https://github.com/pytorch/pytorch/issues/192609) | fftfreq into a column | not in the catalogue | found |
| [#199211](https://github.com/pytorch/pytorch/issues/199211) | isin refuses a transposed matrix | found | found |
| [#200542](https://github.com/pytorch/pytorch/issues/200542) | triu and tril into swapped batch dimensions | found | found |
| [#200599](https://github.com/pytorch/pytorch/issues/200599) | lu_solve with a batch dimension of size 1 | found | found |
| [#201719](https://github.com/pytorch/pytorch/issues/201719) | matrix_exp refuses a channels-last batch | found | found |
| [#203078](https://github.com/pytorch/pytorch/issues/203078) | scatter_add with an expanded index | **missed** | found |
| [#203893](https://github.com/pytorch/pytorch/issues/203893) | _segment_reduce with a batch dimension of size 1 | not in the catalogue | found |
| [#204181](https://github.com/pytorch/pytorch/issues/204181) | fill_diagonal_ with wrap on a narrow view | not in the catalogue | found |
| [#204365](https://github.com/pytorch/pytorch/issues/204365) | oneDNN batch norm with strided weights | not in the catalogue | found |
| [#205063](https://github.com/pytorch/pytorch/issues/205063) | median of an expanded tensor | found | found |
| [#205497](https://github.com/pytorch/pytorch/issues/205497) | fused optimizers with a transposed gradient | not in the catalogue | found |
| [#206219](https://github.com/pytorch/pytorch/issues/206219) | matmul, vector @ matrix, into a column | found | found |
| [#206423](https://github.com/pytorch/pytorch/issues/206423) | narrow_copy into a transposed buffer | found | found |
| [#207526](https://github.com/pytorch/pytorch/issues/207526) | _masked_softmax of a transposed tensor | not in the catalogue | found |
| [#208365](https://github.com/pytorch/pytorch/issues/208365), [#209309](https://github.com/pytorch/pytorch/issues/209309) | batch_norm backward, channels last with width 1 | found | found |
| [#209458](https://github.com/pytorch/pytorch/issues/209458) | gelu into a transposed buffer | found | found |
| [#209459](https://github.com/pytorch/pytorch/issues/209459) | _softmax.out into a transposed buffer | not in the catalogue | found |
| [#209571](https://github.com/pytorch/pytorch/issues/209571) | conv2d backward, grouped, channels last | **missed** | found |

</details>
<!-- /recall -->

## How it works

Each tensor is put into a larger buffer, at a random offset, with random strides: permuted, with gaps, expanded,
overlapping, channels-last, with meaningless strides on dimensions of size 1. The cells that do not belong to it are filled with
poison. Then four questions are asked:

1. **Is the result the same** as for a contiguous copy? The same goes for gradients, and for what is in memory after
   an in-place or `out=` call, whatever the call returned.
2. **Does it stay the same with a different poison?** If not, the operator has read memory that is not its own.
3. **Is the poison intact?** If not, it has written there.
4. **Are the inputs intact?**

The buffer is laid out with NumPy and integer arithmetic, and read back the same way, so a device that gets strides wrong
cannot hide it. Operators run in processes that are allowed to die. Failures are then shrunk, to plainer layouts, fewer
elements and rounder numbers, until a script of a few lines is left.

A hunt also makes up shapes, because many kernels branch on them: it cuts a dimension down to 1, makes it longer, or adds
one. There are no rules about which shapes an operator takes. It is asked, and whatever it accepts in contiguous tensors it has
to handle in others.

```bash
pip install "restride[hunt] @ git+https://github.com/solomonriaz/restride"
restride hunt matmul triu gelu                           # a few operators, seconds
restride hunt --jobs 8 --json mine.json                  # all of them
restride hunt --baseline results/cpu-float.json          # only what is new, for trying out another build
restride show results/cpu-float.json cov                 # the script for a finding
```

## False alarms

A tool like this is only worth something if its findings are true. It has been wrong many times on the way, and each time the tool was
changed and not the list:

* **Rounding.** GPUs add numbers in whatever order threads finish, so identical calls differ in the last digit. Equal numbers have a
  spread of 0 up to rounding, and a matrix with equal rows has a determinant of 0 up to rounding. `restride` nudges the inputs by a few
  units in the last place to see how much the answer moves. That check itself was broken for double precision once, and accused
  `std`, `det` and nine others.
* **Several right answers.** With repeated indices, `max_unpool3d` may keep any of the competing values. Such calls are left out.
* **Intended changes.** Batch norm is supposed to update its running statistics.
* **Wrong arguments.** Some operators accept shapes that make no sense and read whatever is there. If contiguous tensors are left too,
  it is not about the layout.
* **Somebody else's crash.** An operator that corrupts memory may bring down the next one. Now an operator is only blamed if it crashes
  a fresh process.

What is left out on principle, with the reason, is in [`catalogue.py`](src/restride/catalogue.py).

## Limits

* It finds operators that treat layouts differently. One that is wrong in the same way everywhere passes.
* The tensors are small. Code that only runs for tens of thousands of elements is not reached.
* Half precision is not covered: the tolerances would have to be so loose that little could be said.
* The hunts ran on one machine, an M4 Mac. The scripts in `findings/` give the same results on GitHub's Linux runners, except for the one
  that needs an Apple GPU. CUDA has not been tried.
* `torch.compile` is not covered. [NNSmith](https://github.com/ise-uiuc/nnsmith) generates whole models to test compilers.

MIT license.
