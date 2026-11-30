# core/oracle-judge

The judging program: it sets the core's own report of chosen frames of an XF stream beside the
truth oracle's decisions for them (`core/oracle`), and writes where the two disagree.

Its verdict is on structure: which fragment is present at a sample, its coverage against the bytes
the oracle admits, and their order, on the samples it reads decisively; and on colour only where
the oracle computes one (a solid, a lit mesh triangle). It recomputes no pixel and constructs no
admitted order. A gradient's or a shaded path's colour, overlay records (which Cairo paints over
the core's frame), and every sample the oracle reads as unable or open are outside it.

## The one judge

The judge is the oracle's tests' own, `core/oracle/tests/common/judge.rs`, which this crate
compiles by path: the tests and the program read a report by the same text. The program reads a
frame's decisions through the judge's `Index`, built once per frame, where a test indexes the one
pixel it reads. Unlike the oracle, this crate may name any core module: it applies the stream to a
core stream, has the core draw and trace each frame, and reads the trace.

## Command line

```
arachne-oracle-judge frames --xf <stream.xf> --frames <frames.json> --seqs <a,b,...> --out <dir>
                            [--aid] [--cluster-share <f>] [--strong-delta <n>]
arachne-oracle-judge probes --out <dir> [--aid] [--cluster-share <f>] [--strong-delta <n>]
arachne-oracle-judge identity
```

`identity` prints one JSON line, what the binary was built from, and exits 0:
`{"revision": "<40-hex commit>", "dirty": <bool>, "contract_sha256": "<hex>"}`. `revision` is the
commit the checkout's HEAD named at build time (`unknown` outside a git checkout), `dirty` whether
tracked files differed from it then, and `contract_sha256` the SHA-256 of `core/oracle/CONTRACT.md`
as compiled into the binary. `build.rs` reads the first two with git and runs again when HEAD, the
index, the contract or a compiled source changes. A caller binding its results to the contract
compares these with its own checkout, and refuses `unknown`, `dirty: true` or another digest.

Exit 0 when every asked frame has its files, 2 on a usage or input error (a stream that does not
read, a seq the stream or `frames.json` does not hold). `--cluster-share` and `--strong-delta` are
the comparator's thresholds a tie region is read at (defaults 0.0002 and 16).

`frames` applies the stream's deltas in order, and at each asked seq:

1. the oracle decides the frame, else it is `truth_unable` with the oracle's reasons (a stream of
   a newer XF minor than the oracle knows: that frame and every later one). Any refusal of the
   oracle's comes first, whatever the core does with the frame: the frame is uncovered, and the
   core's digest is still recorded where it drew;
2. the core draws the frame without its overlay; its RGBA bytes, row by row, must have the SHA-256
   every `frames.json` entry of that seq gives, else the frame is `unfaithful` (`digest`; or
   `core_apply`, `core_draw` where the core refuses the delta or the frame);
3. the core's trace of that draw is read sample by sample.

`probes` writes each of the core's probe fixtures (the eight class probes, the seam probe and the
paint kinds) to `<dir>/<probe>/stream.xf` and judges its every frame as its own draw gives it,
with a `frames.json` beside the frames' files; `<dir>/probes.json` sums each probe.

`frames.json` (what a case program writes): `[{"seq", "index", "t", "sha256", ...}]`, `sha256` of
the core's pixels before the overlay; an entry whose `seq` is null is a frame with no report and is
not read.

## Reading a sample

A sample is read where something is present: a fragment the oracle admits there, one the report
holds there, or an unbounded fragment whose box holds the pixel.

- **Structure**: the judge's verdict, agreement, mismatch, `truth_unable` (by name) or
  `label_rule_open` (by cause). An agreement is *tied* where it rests on a tie the oracle cannot
  break: a pair labelled `TieBand` or a tie policy, or a fragment whose cover is `Either`. An
  `ExactTie` is decided by paint order: its agreement is decisive. A *decisive* sample is an
  agreement or a mismatch.
- **The visible stack**: the reported fragments, front first, down to and including the first
  that is opaque and covers the sample whole (the *front*). A mismatch every reason of which lies
  behind the front, on the oracle's affirmative facts, changes nothing a viewer sees. The facts:
  the front covers the sample for certain and whole (least admitted cell byte 255) and its least
  admitted alpha is 255; the sample's admitted orders are decided pair by pair (no label among
  the fragments present, every pair's edges known and not `truth_unable`, no three in a ring);
  and the front is in front, in every admitted order, of both fragments of an order both
  reported behind it, of a required fragment the report lacks, or of a fragment whose cell bytes
  are outside the admitted bytes behind it. Such a sample is counted `hidden_differences`, read
  as an agreement, and is in no mismatch set. Everything else counts: a fragment shown where the
  oracle admits none of it, a label placed outside the label rule's orders (`LABL`), a reason the
  judge cannot name, and any reason where the facts leave the order unresolved.
- **Colour**, where the structure agrees: each visible fragment whose colour the oracle computes
  is compared with the core's reported premultiplied colour; more than 2 of 255 outside the
  admitted bytes in any channel is a colour mismatch of that size. A visible fragment whose colour
  the oracle does not compute counts the sample `colour_outside`.
- **Strength** of a member pixel, 1 to 255: for order mismatches between two fragments whose
  colours the oracle computes, the largest channel difference between their reported colours,
  summed over the pixel's mismatched samples, divided by 16, rounded up; for a colour mismatch its
  size; 255 for presence or coverage, for an order involving a fragment whose colour the oracle
  does not compute, for a misplaced label, or where the judge cannot name the fragments. The pixel
  takes the largest.

## Files, per frame, in `<dir>/<seq>/`

- `frame.json`:
  `{"seq", "status": "judged" | "truth_unable" | "unfaithful", "refused": [{"reason", "detail"}],
  "size": [w, h], "samples", "decisive", "agree", "tie": {"band", "either", "policy", "exact"},
  "unable": {<name>: n}, "open": {<name>: n}, "mismatch": {"order", "presence", "coverage",
  "colour"}, "hidden_differences", "colour_outside", "excess": {"reads", "over", "untested"},
  "groups": [...],
  "tie_regions": [...], "footprints": {...}, "by_object": {...}, "by_pair": {...}}`.
  - `samples` is `agree` + the tied + the unable + the open + the mismatched; `decisive` is `agree`
    + the mismatched. A tied sample is counted once, under the first of `band`, `either` and
    `policy` that holds; `tie.exact` counts agreements an exact tie's paint order decided, within
    `agree`; `hidden_differences` are within `agree`. A mismatched sample is counted once, under
    `presence`, else `coverage`, else `order`; `colour` where the structure agreed.
  - `excess`: the core's depth reads tested against the oracle's band (contract §6, the soundness
    test of `R`), those above it, and `untested`, the reads no band tests (an entry the oracle has
    no fragment for, no row for the read, or a row not bounded at the sample).
  - `groups`: the mismatch set's 8-connected groups, `{"box", "pixels", "samples", "objects",
    "kind", "name", "peak"}`: `kind` one of `order`, `presence`, `coverage`, `colour` or `mixed`;
    `name` the judge's (`mismatch`, `zero_alpha_fragment`, `invisible_registry_offer`,
    `label_plate_model`, or `colour`) or `mixed`; `peak` the strongest pixel.
  - `tie_regions`: 8-connected regions larger than the cluster share whose samples tie two
    reported fragments (one of them visible) whose colours the oracle computes and differ by more
    than `strong_delta`, `{"box", "pixels", "objects", "peak"}`. A sample ties a pair where the
    oracle labels it `TieBand` or a tie policy and the report holds both present there, whatever
    else the sample reads: a pixel tied and mismatched is in both its tie region and the mismatch
    set. `ties.png` maps each pixel to its region.
  - `footprints`: per object, by the stable id of the stream's object table, `{"shown", "must",
    "may", "missing", "extra", "presence", "source"}`, each area `{"pixels", "box"}` or null:
    `shown` where the core shows it (in a visible stack at a sample at least); `must` where the
    oracle says it must show (it covers a sample for certain, its place there is decided, and
    nothing that may stand in front of it may hide it). A place is decided where the sample's
    orders are decided pair by pair, or where the label rule puts every label present in front
    (no `LABL` row of theirs but `front`): the labels then stand in paint order among themselves,
    and the others behind them where their orders are decided pair by pair; `may` where the
    oracle admits some coverage of it; `missing` = `must` not `shown`; `extra` = `shown` not
    `may`. `presence` reads the object whole: `"missing"` where it must show somewhere and is
    shown nowhere, `"extra"` where it is shown and every pixel it is shown at is outside `may`,
    else null; the areas say where it is partly wrong.
  - `by_object`: per object, the samples where a fragment of it is present on either side,
    `{"decisive", "agree", "tie", "unable", "open", "mismatch", "colour_outside"}`.
  - `by_pair`: per pair of objects whose fragments met at a sample (each present there on either
    side), keyed `"<a>|<b>"` with the two stable ids sorted bytewise, `{"tie", "exact",
    "decisive", "mismatch"}`: `tie` the samples where the oracle ties a fragment of one with a
    fragment of the other (`TieBand`, `ExactTie` or a tie policy, whatever the sample reads),
    `exact` those of them where the tie is an `ExactTie` (coincident fragments, which paint order
    decides: those samples are decisive, not tied); of the samples where both met, the decisive
    and the mismatched. Two fragments of one object make no pair.
  - Boxes are `[x0, y0, x1, y1]`, half-open. An unjudged frame has its status, its reasons and
    zero counts.
- `members.png`, judged frames: one byte per pixel, 0 or the pixel's strength.
- `classes.png`, judged frames: one byte per pixel, 0 nothing drawn, 1 every sample decisive and
  agreeing, 2 some sample tied, 3 some sample unable or open, 4 some sample mismatched (the highest
  that applies).
- `decisive.png`, judged frames: one byte per pixel, how many of its 16 samples are decisive
  (agreeing, hidden differences included, or mismatched), 0 to 16; summed over the frame it is
  `decisive`.
- `ties.png`, judged frames: per pixel, the tie region it is in, as its index into `tie_regions`
  counted from 1, or 0; independent of `classes.png`'s precedence. One byte per pixel where the
  frame has at most 255 regions; past that the file is 16-bit greyscale (two bytes per pixel,
  big-endian as PNG stores them), so every index fits up to 65,535 regions.
- `aid.png`, with `--aid`: each member pixel by its strength, pale to red, over the core's frame
  dimmed. For triage and sheets; nothing reads it.

## Tests

`bash core/ci/oracle_judge.sh` (the CI gate `core-oracle-judge`): formatting, clippy, and the
crate's tests, which plant defects in the core's real report of small scenes and of the probe
fixtures and check what each frame's files say.
