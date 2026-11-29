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
```

Exit 0 when every asked frame has its files, 2 on a usage or input error (a stream that does not
read, a seq the stream or `frames.json` does not hold). `--cluster-share` and `--strong-delta` are
the comparator's thresholds a tie region is read at (defaults 0.0002 and 16).

`frames` applies the stream's deltas in order, and at each asked seq:

1. the core draws the frame without its overlay; its RGBA bytes, row by row, must have the SHA-256
   every `frames.json` entry of that seq gives, else the frame is `unfaithful` (`digest`; or
   `core_apply`, `core_draw` where the core refuses the delta or the frame);
2. the oracle decides the frame, else it is `truth_unable` with the oracle's reasons (a stream of
   a newer XF minor than the oracle knows: that frame and every later one);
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
  behind the front changes nothing a viewer sees: an order of two fragments both reported behind
  it where the oracle admits the front in front of both; a required fragment the report lacks, or
  a fragment's cell bytes outside the admitted bytes behind the front, where the oracle puts it
  behind the front. It is counted `hidden_differences`, read as an agreement, and is in no
  mismatch set. A fragment shown where the oracle admits none of it, and a reason the judge cannot
  name, always count.
- **Colour**, where the structure agrees: each visible fragment whose colour the oracle computes
  is compared with the core's reported premultiplied colour; more than 2 of 255 outside the
  admitted bytes in any channel is a colour mismatch of that size. A visible fragment whose colour
  the oracle does not compute counts the sample `colour_outside`.
- **Strength** of a member pixel, 1 to 255: for order mismatches, the largest channel difference
  between the two fragments' reported colours, summed over the pixel's mismatched samples, divided
  by 16, rounded up; for a colour mismatch its size; 255 for presence or coverage, or where the
  judge cannot name the fragments. The pixel takes the largest.

## Files, per frame, in `<dir>/<seq>/`

- `frame.json`:
  `{"seq", "status": "judged" | "truth_unable" | "unfaithful", "refused": [{"reason", "detail"}],
  "size": [w, h], "samples", "decisive", "agree", "tie": {"band", "either", "policy", "exact"},
  "unable": {<name>: n}, "open": {<name>: n}, "mismatch": {"order", "presence", "coverage",
  "colour"}, "hidden_differences", "colour_outside", "excess": {"reads", "over"}, "groups": [...],
  "tie_regions": [...], "footprints": {...}, "by_object": {...}}`.
  - `samples` is `agree` + the tied + the unable + the open + the mismatched; `decisive` is `agree`
    + the mismatched. A tied sample is counted once, under the first of `band`, `either` and
    `policy` that holds; `tie.exact` counts agreements an exact tie's paint order decided, within
    `agree`; `hidden_differences` are within `agree`. A mismatched sample is counted once, under
    `presence`, else `coverage`, else `order`; `colour` where the structure agreed.
  - `excess`: the core's depth reads tested against the oracle's band (contract §6, the soundness
    test of `R`) and those above it.
  - `groups`: the mismatch set's 8-connected groups, `{"box", "pixels", "samples", "objects",
    "kind", "name", "peak"}`: `kind` one of `order`, `presence`, `coverage`, `colour` or `mixed`;
    `name` the judge's (`mismatch`, `zero_alpha_fragment`, `invisible_registry_offer`,
    `label_plate_model`, or `colour`) or `mixed`; `peak` the strongest pixel.
  - `tie_regions`: 8-connected regions larger than the cluster share whose agreeing samples tie
    two reported fragments (one of them visible) whose colours differ by more than
    `strong_delta`, `{"box", "pixels", "objects", "peak"}`.
  - `footprints`: per object, by the stable id of the stream's object table, `{"shown", "must",
    "may", "missing", "extra", "source"}`, each area `{"pixels", "box"}` or null: `shown` where
    the core shows it (in a visible stack at a sample at least); `must` where the oracle says it
    must show (it covers a sample for certain and nothing it may lie behind may hide it there);
    `may` where the oracle admits some coverage of it; `missing` = `must` not `shown`; `extra` =
    `shown` not `may`.
  - `by_object`: per object, the samples where a fragment of it is present on either side,
    `{"decisive", "agree", "tie", "unable", "open", "mismatch", "colour_outside"}`.
  - Boxes are `[x0, y0, x1, y1]`, half-open. An unjudged frame has its status, its reasons and
    zero counts.
- `members.png`, judged frames: one byte per pixel, 0 or the pixel's strength.
- `classes.png`, judged frames: one byte per pixel, 0 nothing drawn, 1 every sample decisive and
  agreeing, 2 some sample tied, 3 some sample unable or open, 4 some sample mismatched (the highest
  that applies).
- `aid.png`, with `--aid`: each member pixel by its strength, pale to red, over the core's frame
  dimmed. For triage and sheets; nothing reads it.

## Tests

`bash core/ci/oracle_judge.sh` (the CI gate `core-oracle-judge`): formatting, clippy, and the
crate's tests, which plant defects in the core's real report of small scenes and of the probe
fixtures and check what each frame's files say.
