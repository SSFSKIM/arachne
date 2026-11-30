# Tech debt

Known gaps kept on record rather than fixed, each with the test that
reproduces it; first, what the stepping tick rests on, which the gaps are
measured against.

## What a stepping tick rests on (`arachne/timeline/ticking.py`)

Not debt: the semantics of the stepping tick, each part with how it holds.

1. **Which ticks step.** A tick no frame of the grid reads, no event falls
   on, not the play's last, in a play without a stop condition
   (`PlayRun.stepping_ticks`, `recorder.py`). The others are full: every
   callback runs, in CE's phase order.
2. **What a stepping tick runs:** every interpolation (the functions of
   `UpdateFromFunc` and `UpdateFromAlphaFunc` among it), the camera's
   inputs (its fixed-orientation centre functions among them), and the
   callbacks whose own code loads the `dt` they are handed; nothing else.
   A mobject's updater is handed `dt` when its signature names it, as its
   second positional argument (`loads_dt`, as CE's `Mobject.update` calls
   it); a scene's updater always is, as its first (`scene_updater_loads_dt`,
   as CE's `Scene.update_self` calls it). Whatever the parameter receiving
   that argument is named, a callback counts as loading `dt` unless its own
   code has a positional parameter there and never reads it
   (`_handed_slot_loaded`, `_slot_loaded`: past a bound method's receiver;
   an argument landing in `*args` counts as read; the 3.13
   superinstructions decoded slot by slot; an inner function closing over
   it or a read of its own frame counts as reading). Each is judged as it
   is called (`skipping`, consulted by `Mobject.update` and
   `Scene.update_self`), so one that joins as the play runs is judged alike.
3. **A play whose updaters a stepping tick could not leave out ticks
   everything** (`tick.ungoverned`): a mobject's own `update`, a camera
   drawing other cameras. Checked when the play is planned and again when
   the structure (`current_structure`) differs from its plan's, before a
   stepping tick (`PlayRun.stepping_plan`): a play found ungoverned then
   ticks everything from that tick on; otherwise the tick steps by the new
   plan, a structure change alone making no tick full. The scene's own
   `update_to_time`, `update_mobjects` and `update_self` (on its class or
   its object) are frame hooks (`arachne/timeline/hooks.py`): they run at
   the full ticks a frame reads and a stepping tick runs the engine's
   bodies, so they make no tick full. Tests:
   `tests/timeline/test_soundness.py::test_a_mobject_whose_update_is_replaced_ticks`,
   `tests/timeline/test_stepping.py::test_a_scene_running_its_own_update_mobjects_steps_and_runs_it_at_frames`.
4. **What a dt reader of a dt-free value sees between frames** is that value
   as of the last full tick, as CE shows it once per frame: a dt-loading
   callback sees a dt-free output one frame old between frames (an approved
   break, 2026-11-03). So a dt updater checking a dt-free updater's output
   against what interpolation moves fails between frames where ticking
   everything holds; a check meant to read what the viewer sees reads at
   frames
   (`tests/timeline/test_stepping.py::test_approved_break_a_dt_check_sees_a_dt_free_output_a_frame_old`).
5. **The stepping run is held against the same semantics computed by brute
   force** (`arachne/timeline/reference.py`, `Recorder(stepping="brute_force")`,
   a verification mode): every scene of the stepping fixtures keeps the same
   captures and tick counts both ways
   (`tests/timeline/test_brute_force.py::test_stepping_keeps_what_brute_force_keeps`).
   The brute-force run makes and reads no plan and has its own judges of
   `dt` (`::test_brute_force_never_enters_the_plan` patches planning, the
   stepping path's judges and the plan to raise); the judges are held alike
   on the forms of `::test_brute_force_and_stepping_judge_dt_alike` and
   `::test_brute_force_and_stepping_judge_scene_updaters_alike`. Its limits
   are listed under "What the brute-force check does not check".
6. **Hooks only observe** (`on_tick`, `on_step`): not enforced; see Hooks.

## The stepping tick's known limits (`arachne/timeline/ticking.py`)

Each limit states its direction against the stated semantics: **runs every
tick** (conservative: the callback runs as when ticking everything, so no
integration is lost) or **skipped** (work the semantics runs between frames
is left out: not conservative). Forms that take deliberate construction are
recorded here rather than chased; where a probe scene exists it is kept as a
strict xfail in `tests/timeline/test_stepping.py`, passing once the limit is
lifted.

- **A callee reading its caller's frame is not seen. Direction: skipped, not
  conservative.** An updater that never loads `dt` but calls a helper reading
  `sys._getframe(1).f_locals["dt"]` is judged dt-free and runs at the full
  ticks only, while CE hands it `dt` at every frame and ticking everything at
  every tick: a real integrator loses its steps between frames. Only the
  updater's own code is read; following every callee for frame reads is not
  attempted. Met by no measured scene.
  (`::test_known_limit_a_callee_reading_its_callers_dt_integrates`, scene
  `CalleeReadsCallersDt`.)
- **A callable whose executed code is not certain counts as loading dt.
  Direction: runs every tick, conservative.** Only a plain function's code,
  or a bound method's whose function is plain, matched by exact type, is
  read (`_handed_slot_loaded`, `reference._own_code`). A `partial`, a
  callable object, a builtin, or a proxy exposing some function's
  `__code__` while its own `__call__` runs, counts as loading, so one with a
  dead `dt` runs at every tick, as ticking everything runs it, where the
  semantics would run it at frames only. Unwrapping a `partial`, or reading
  a callable object's `__call__`, is precision work.
  (`::test_known_limit_a_dead_dt_partial_runs_at_frames_only`, scene
  `DeadDtPartial`.)
- **Fallbacks that turn on mid-play are not all re-checked. Direction:
  skipped, not conservative.** The stated semantics ticks everything once a
  play's updaters may run where a stepping tick could not leave one out;
  missed, the play keeps stepping, its dt-free updaters running at frames
  only as in a governed play (whatever the replacement runs itself still
  runs at every tick). The stepping run re-checks the ungoverned cases only
  when the structure changes before a stepping tick: a mobject's `update`
  replaced on an instance mid-play, with no structure change, keeps the play
  stepping; the brute-force run re-checks at every tick, so the gate's
  comparison catches that case.
- **History-keeping interpolations run per 60 Hz tick where CE runs them
  per frame. Direction: runs every tick** (break 4, approved). The functions
  of `UpdateFromFunc` and `UpdateFromAlphaFunc` are interpolation and run at
  every tick: one that keeps history (appends, counts, integrates on its
  own) is called 60 times a second where CE calls it once a frame, twice
  CE's count at a 30 fps final, not only at draft rates. To measure: how
  often production scenes run a history-keeping one.
- **Per-tick costs left as they are. Direction: none** (cost, not frames).
  Each callback at a stepping tick costs an `inspect.signature` (a mobject
  updater, again in `Mobject.update` to choose the call form), a cache
  lookup by code object in `_slot_loaded`, and before every stepping tick a
  `current_structure` walk of every family. None is cached further: a
  signature depends on the callable (a wrapper, a `partial`, a
  `__signature__`), not on its code. To measure on production scenes before
  any is optimised.

## What the brute-force check does not check (`arachne/timeline/reference.py`)

- **It checks the optimisation, not conformance with CE.** Both runs follow
  the same stated semantics; a semantics that departs from CE departs in
  both. What the two runs share, and so cannot disagree on:
  - the assumption that a mobject updater is handed `dt` when its signature
    names it, as its second positional argument, and that a callback reads
    it only through its own code's positional parameter receiving it. The
    judges themselves are written apart (`ticking._handed_slot_loaded` and
    `reference._reads_argument` share no code or cache) and each follows the
    argument into the positional parameters of code it is certain the call
    runs (a plain function, a bound method of one, by exact type), so a
    `functools.wraps` wrapper, a proxy, or a dt landing in `*args`, counts as
    loading in both;
  - the list of names through which code reads its own frame
    (`_FRAME_ACCESS` and `_FRAME_READERS`, one list copied);
  - where events and stop conditions come from (`PlayRecord.events`,
    `Scene.stop_condition`) and which tick a frame reads (`Recorder.keeps`);
  - which plays are ungoverned (`admission._update_replaced`,
    `dispatch.user_overrides`, the camera's displays);
  - where the scene's frame hooks run (`Recorder.reads`, `PlayRun.frame`):
    both runs dispatch them at the same instants, which are full ticks in
    both.

## Hooks (`arachne/timeline/recorder.py`)

- **`on_tick` and `on_step` must only observe, and nothing enforces it.**
  They are diagnostics, called after each tick of a ticked play. A hook
  that writes what a dt reader reads, or what a dt-free callback left out
  would have written, leaves the frames undefined: neither those of
  stepping nor those of ticking everything. Enforcing it would take a
  digest of the scene at every tick; their one consumer is an instrument
  that only reads. `on_start` is safe: the play's ticks begin from whatever
  it left.

## Content keys (`arachne/timeline/record.py`)

- **A rounded key tells numbers apart by which side of a rounding boundary
  they fall on, not by how far apart they are.** `_value_key` rounds a
  value's floats to `decimals` and hashes the result, so two keys are equal
  exactly when every number rounds alike. Two coordinates one ulp apart
  (2.2e-16) on either side of a boundary key apart (`-0.9213813375` and
  `-0.9213813374999997` round to 9 decimals differently), while two 9e-10
  apart inside one bin key alike. `PlayRecord.sample_keys`
  (`SAMPLE_DECIMALS` = 9) decides with it whether a stepping run's captures
  match another run's. On one measured scene, differences of
  one ulp at a few play starts put glyph coordinates on a 10th-decimal
  half-way point, and rounding flipped some of them, so their nodes keyed
  apart. At 6, 7, 8, 10, 11 or 12 decimals none flip. An execution's
  `divergence` compares unrounded keys (`content_key()`), which tell apart
  any two values that differ at all. The planned restore work inherits the
  limit if it compares state by key. Every flip fails safe:
  - a sample-key comparison reports a difference stepping did not make;
  - a divergence is logged where nothing a frame reads moved;
  - a restore is refused and the scene runs forward.

  No key agrees where values differ by more than a bin's width. The fix:
  when two keys differ, compare the raw values the captures still hold,
  within 1e-9, before reporting a difference, and keep the key as the fast
  path for equality. Reproducer:
  `tests/timeline/test_sample_keys.py::test_a_sample_key_rounds_numbers_so_nearness_does_not_decide_equality`
  (it asserts today's behaviour).
- **A set holding several mobjects of one type keys which they are in the
  set's own order.** A field's key (`arachne/timeline/keys.py`) stands a
  mobject in as its type, and the consumer keys which mobject each is by
  its place in the walk, in the order the key met them. A set's parts are
  sorted by their keys, and mobjects of one type tie, so they keep the
  set's iteration order, which follows their identities. Two executions
  holding the same mobjects in such a set can key apart; never alike where
  they differ. No mobject the engine exports holds one. The fix: order the
  tied references by their places in the walk before keying them.
- **A key over its budget or depth names only the outermost value's type,
  and data-heavy fields become markers.** A field holding more than
  `BUDGET` parts (a list of 100,000 numbers, say) or values nested deeper
  than `DEPTH` keys as a marker naming the field's own type, not the part
  that made it large or deep. Such a field is a difference in every
  comparison, so its scene diverges from itself and its state plays are
  demoted: conservative, at the cost of speed. The fix, if a scene needs
  it: key long runs of numbers as one array, and name the deepest type met.
- **A dict built from a set's iteration keys apart across processes.** A
  dict keys its items in the order it holds them, since code iterating it
  reads that order (a colour map applied in order, where substrings
  overlap). Where the order comes from iterating a set of strings, it
  follows the process's string hash seed, so such a dict keys apart in two
  processes, and a render checked against a kept summary diverges. That
  is honest: the scene can draw differently in the two. It only costs a
  demotion or a divergence, never a stale answer. The fix, if a scene
  needs it: build the dict from a sorted sequence.
- **A scene's own cache is a marker.** CPython's `functools` caches expose
  no entries, and a call returns them. A cache of an engine function of its
  arguments alone keys as that function; every other cache (a scene's own,
  and the engine's few that read the fonts installed or files) is a marker
  naming it, so a play holding one is demoted and its scene diverges from
  itself. The fix, if a scene needs it: key a cache whose function the
  admission proves reads its arguments alone as that function.
- **Standard-library values whose state lives in C are markers.** A
  `decimal.Decimal`, a `datetime.date` or a `datetime.datetime` on a field
  keys as the marker (its layout is not `object`'s), so its scene diverges
  from itself. The fix: key each by its exact value (`repr`, or its fields),
  as `Fraction` and `range` already are.
- **An object whose `__slots__` names `"__dict__"` is a marker.** The slot
  count the layout check subtracts includes `__dict__`, which holds no slot
  pointer of its own, so the object reads as holding state outside Python.
  The fix: leave `__dict__` and `__weakref__` out of that count.
- **The engine-cache inventory test reads decorators only.** It finds
  `@cache` and `@lru_cache` on module and class functions; a cache made in a
  nested function, by calling `functools.cache(f)`, or a `cached_property`
  would escape it (the engine has none of the first two today). The fix:
  walk every function body, and calls, as well as decorators.
- **Two caches read engine source but are classed pure.** The dispatch
  reader caches (`_reads`, `_protocols`) parse the engine's own source,
  which is fixed for a process; only engine-private names reach them, so no
  scene can hold one on a field. Reclass them as reading if that changes.
- **Keying every field costs time at each capture.** Against the engine
  before full key coverage, `play_keys` and `summarize` take a median 2.19x
  per scene, p95 6.95 s and max 9.90 s, over a run of real scenes;
  `Session.open` is unchanged. Candidate: reuse the key of every node whose
  version has not changed since the last play, so a capture keys only what
  moved.

## Convex hulls (`arachne/utils/qhull.py`)

- **A convex hull's points come out in an order that differs between
  processes.** The hull walks sets of points and facets; a point hashes by
  its coordinates' bytes, so the sets iterate in an order that follows the
  process's string hash seed, and `ConvexHull` and `ConvexHull3D` build
  their points in that order. Two processes of one scene with a hull never
  key it alike (one process, or a fixed `PYTHONHASHSEED`, does). The fix:
  iterate the facets in a sorted order. The comparison across processes
  leaves the two classes out for it:
  `tests/timeline/key_scenes.py` (`UNSTABLE_ACROSS_PROCESSES`).

## The draw route (`arachne/timeline/dispatch.py`)

- **A refused draw costs the scene a second execution.** A class whose
  drawing calls the scene's code (`draw_refusal`: an override of a draw
  method or a drawn protocol, `__deepcopy__` and `__hash__` among them)
  refuses the record, and the scene is executed again, drawn as it runs
  from the first refused play. A scene that ticks every play then pays for
  its ticks twice: its record run and its live run. Reproducer:
  `tests/timeline/test_draw_refusals.py::test_every_play_from_the_first_refused_on_is_drawn_as_the_scene_runs`
  (`execution.number == 2`). The fix is to keep the first execution's
  plays up to the refusal, or to know the refusal before the first run
  (the class's definitions are readable once the scene module is loaded).

## Trusted admission (`arachne/timeline/rates.py`)

- **An admitted closure is checked once, when its play begins.** `engine_rate`
  and `admitted_path` read a factory closure's code and cells at admission;
  the trusted snapshot then keeps `rate_func` by reference
  (`routes.snapshot_animations`), so a scene that reassigns the closure's
  `__code__` or a cell's `cell_contents` after admission is evaluated
  through code admission never saw. That is surgery on an engine-made
  object, outside what the proof covers. Direction, if it is ever wanted:
  snapshot the validated code and cell contents at admission and check
  them again when a trusted instant is evaluated.

## Execution summaries (`arachne/timeline/execution.py`)

- **A supplied camera background is hashed again at every capture
  summarised.** `summarize` digests `CameraExtras.background` (a full
  picture, read-only) once per state it walks, though a scene that set it
  once shares one array across every capture. Cache the digest by the
  array's identity before summaries are measured at corpus scale.

## The forward fallback (`arachne/timeline/fallback.py`)

- **A record refusing drawing from its first play is not compared with its
  forward run at all.** A play drawn as it runs may write what it draws
  into the scene, from its static picture on (a zoomed display's picture,
  the points of what a `MappingCamera` with `allow_object_intrusion`
  maps), which the record's execution, drawing nothing, never holds; so
  only the plays before the first such play are compared, and a changed
  input goes unreported there (`ForwardRun.compared_plays`; a
  `MappingCamera` scene compares none,
  `test_a_mapping_camera_scene_answers_its_grid_instants_with_one_execution`).
  Direction: compare in full, per refusal reason, for cameras whose drawing
  writes nothing into the scene (a `MappingCamera` that copies what it
  maps).

## Scene hooks (`arachne/timeline/hooks.py`)

- **A frame hook's effects are recorded where a frame reads them, not
  between.** A trusted play's analytic answer between its samples
  interpolates its animations from the last sample and runs no hook, so
  what a hook writes shows there as of that sample. Direction: none; a
  render's frames are all samples.
- **At a rate that does not divide 60 a ticked play's hook sees the tick a
  frame reads,** up to 1/60 s before the frame (`t` and the clock are the
  tick's), and above 60 fps one hook serves several frames.
- **A stop condition that first holds at a tick a frame reads ends the play
  there, after that tick's hooks ran**: the hook's `t` is the play's own
  length, where CE's frame lies a frame inside its longer play. CE also
  calls the hooks at the frame its condition first holds.
- **An execution abandoned for re-execution is not torn down**, as CE tears
  down no run that raised: what its `setup` opened stays open
  (`tests/timeline/test_draw_refusals.py::test_a_retry_tears_down_only_the_execution_that_completes`).
- **A play's cache key is computed before `play_internal` runs, as in CE.**
  A run time the scene chooses inside the hook (its own `get_run_time`
  answering otherwise the second time, an animation lengthened there) is
  outside the cache identity, so a warm cache hit reuses the segment an
  earlier render wrote under that key, whatever its length, an empty one
  included. Direction: key the segment on the span the play's body takes,
  which CE would need as well.
- **A hook with effects outside the scene (a print, a file) runs once per
  execution**, so twice for a scene executed again.

## The core's depth keys (`core/src/points.rs`, `core/src/project.rs`)

- **A point within about 1e-6 of an off-grid eye can key behind it.** A
  projected point takes the key of the camera-facing plane through it
  (`FacingPlanes::at`, called from `core/src/points.rs` where a projected
  point's depth is chosen). The plane's offset is rounded to the shared grid,
  so for a point that close to an eye off that grid the rounded plane can
  cross the eye, and the point keys as if behind the camera. No known scene puts
  a point there, and no test reproduces it yet. Direction: when
  the rounded plane crosses the eye, fall back to the point's own key, as
  `at` already does when no shared plane applies.

## Live frames in XF (`arachne/frame_ir/live.py`)

- **A live play's static picture and its frames share one stream, and each
  capture prunes the other's records.** `LiveFrames` draws a frozen play's
  static picture (`begin`) and then its frames through the same camera, so
  the camera's live stream sees the two kinds of capture alternate;
  `keep_only` keeps only the slots the last capture drew, and the next one
  uploads the other's records again. The frames are right (each delta is
  whole against the stream), but the uploads repeat, which costs the core's
  no-draw path the work the IR is meant to save. The fix is a stream
  per capture role (static, frames), as `painter_for` keeps for record
  drawing. Reproducer: a live scene with a frozen wait over static
  mobjects, its deltas kept with `IrCairoPainter.keep_all` (the static
  records set again in each frame's delta).

## Replaced camera methods (`arachne/timeline/camera_code.py`)

- **The replaced-camera detector covers every engine camera member.**
  `replaced_methods` counts any member of an engine camera class the
  scene's code replaced (on the class or the instance), not only the
  methods a draw calls, so a replaced member that never affects drawing
  still sends the camera to Cairo (`render.fallback`) or, where a record
  reads the detector, refuses it. A concrete case: an instance patch of
  `display_multiple_vectorized_mobjects` falls back, though the camera
  never calls it through the instance (`display_funcs` binds the method
  when the camera is made). Narrow it to the display path's methods only
  if a case is ever refused over a member that does not affect drawing
  (the refusal names the member).
- **Lint reads a camera's replaced display entries from the live camera at
  query time.** A scene that rewires a display entry during some plays and
  restores it before the end gets no `CameraReplaced` mark, and the leaf
  memo does not refuse. The draw is unaffected, because each frame's
  detector falls back to Cairo. Closing it means lint accumulating the
  detector per play.

## Restored frames on a described path (`arachne/timeline/draw.py`)

- **A restore on `ir_cairo` repaints from scratch.** A restored frame is
  painted by a painter of its own (`Drawing.restored`), so that nothing a
  restore builds stays in the record's stream; it extracts and uploads the
  whole frame each time. That is about 4x per restore on image-heavy scenes
  (92 ms against 22.5 ms at 854x480) and about 1x in 3D. Remedy: cache image
  uploads across restores (they are immutable), or give the restore a
  copy-on-write view of the record's stream.

## Draw reuse (`arachne/timeline/draw.py`)

- **Whether a drawing reuses frames is decided when it is made.** `Drawing` checks its camera's class and replaced
  methods once, as it is constructed. A caller that replaces a camera method while it still holds that drawing
  can be given a frame drawn before the change. The engine makes a new drawing for every play and every session
  operation, so none of its paths does this, and it is not a supported use. Direction: none unless a caller
  needs to patch a camera mid-drawing; then the check moves to each frame.
- **A write through a frozen value's owning array is not supported.** A camera's background, a mobject's points
  and an image's pixels are read-only arrays that refuse writes and refuse being made writable, and draw reuse
  keys them by identity: a change makes a new array. The plain array that owns their memory (`.base`) can still
  be made writable and written; a frame reused after such a write shows the value before it, as would anything
  else that shares the value. Direction: none; a change goes through the setters.

## Video output (`arachne/scene/scene_file_writer.py`, `arachne/scene/video_segment_encoder.py`)

- **A video with gaps declares no frame rate a frame-rate probe reads.** MP4 and MOV store each frame's time, not a
  rate, so a probe's rate is a guess from the times (ffprobe's `r_frame_rate` is their greatest common step: a
  scene whose runs all last two frames reads as half its rate, a title held for 2 s as 1/2). H.264 declares the
  scene's rate in its stream header, and that stays exact; other codecs declare none. Every frame's time is on the
  frame grid, the time base one frame. `hold_gaps` is off by default
  (`tests/test_scene_rendering/test_hold_gaps.py::test_the_default_encoder_writes_gaps_without_b_frames`).
  Direction: whoever reads a video with gaps reads H.264's declared rate, or the scene's.
- **An encoder's thread share misses a thread count spelled with quotes or escapes.** `with_thread_share`
  (`arachne/_config/video_encoder.py`) caps `threads` in x264's own option lists as plainly written
  (`threads=8`); FFmpeg also reads a quoted or escaped name or value there (`'threads'=8`, `thr\eads=8`), which
  the cap leaves as asked. What it costs is processors oversubscribed while encoders run at once, not a wrong
  frame, and only for options written that way by hand. Direction: read the count the opened encoder applies,
  or decode the lists as FFmpeg does before capping
  (`tests/test_scene_rendering/test_hold_gaps.py::test_threads_asked_for_are_capped_at_the_share`).
- **Many workers may run more x264 threads than there are processors.** libx264's thread count is pinned to four
  frame threads on every host (`X264_THREADS`, `arachne/_config/video_encoder.py`), so its bytes do not depend on
  the runner, and `with_thread_share` leaves that pinned count alone: a render with N workers encodes on up to
  N × 4 threads (N × 4 × `max_inflight_encoders` when that is set above its default of 1), which may compete for
  the processors with drawing. What it may cost is wall time, not a frame.
  Direction: if a measurement shows the cost, divide the frame threads by an amount fixed per render (from the
  worker count asked for), never per host
  (`tests/test_scene_rendering/test_hold_gaps.py::test_libx264_s_pinned_threads_are_not_capped`).

## What a frame drawn from the record reads (`arachne/timeline/record.py`)

- **A display of another camera costs one picture a play.** A display of a camera the scene's camera does not draw
  into keeps that camera's picture once a play (`Capture.pictures`), shared with the play before while it is the
  same: a picture that changes only between plays costs one copy a play, 7.9 MiB at 1920x1080 and 1.6 MiB at
  854x480, kept for the execution. A picture that changes during a play refuses the record from that play
  (`camera.display_redrawn`), so the scene is executed again and drawn as it runs from there, rather than keep a
  copy at each capture (7.9 MiB each at 1920x1080, about 4.7 GB for ten seconds at 60 fps). Each capture compares
  the picture with the last one kept: 0.6 to 0.7 ms at 1920x1080, 0.1 ms at 854x480. Reproducers:
  `tests/timeline/test_cameras.py::test_a_display_repainted_between_plays_keeps_a_picture_a_play` and
  `::test_a_display_repainted_during_a_play_draws_that_play_live`.
- **An execution summary does not cover a capture's depth references or pictures.** `summarize` digests each
  capture's mobject states, lists and camera inputs, not `Capture.references` (a depth reference point the scene
  may not hold) nor `Capture.pictures` (another camera's picture). Two executions that differ only there summarise
  alike, so a comparison of them reports no divergence where there is one: the probe's (`Session.compare`), a
  forward run's (`fallback.py`) and a render's self-check (`server/render.py`). No frame is wrong for it: a
  summary selects no frame and no answer (each run draws from its own record, and kept answers are keyed by
  manifest, not by summary), so what is lost is a report. A summary needs, per capture, each reference's mobject
  position and point, and each picture's display position and a digest of its pixels (one per kept array, by
  identity, as the background's should be). A content key (`RegisteredState.content_key`,
  `PlayRecord.sample_keys`) is a state's, and neither is part of one.
- **Not debt: an image painted in place at its size keeps showing the pixels first read.** A camera keeps its
  read of a fill's image per name (`str(image)`, `BackgroundColoredVMobjectDisplayer.get_background_array`),
  so a scene that paints into the image without changing its name (its mode, size or identity) goes on showing
  the pixels that camera read first; drawing from the record does the same (`Record.image_read`). A renamed
  image (shrunk in place) is read anew, and each camera keeps its own reads. Reproducers:
  `tests/timeline/test_cameras.py::test_an_image_painted_in_place_is_drawn_as_the_camera_first_read_it`,
  `::test_an_image_renamed_in_place_is_read_anew`, `::test_each_camera_keeps_its_own_first_read_of_an_image`.
- **On `ir_cairo`, a path filled from an image can't be drawn inside a display.** A frame is one description,
  one record per mobject, and a display's camera reads the image at its own pixel shape, so a path both cameras
  draw is `render.unable` ("drawn two ways in one frame"); before, the display's drawer, which is given no
  images, failed to open the image's name as a file. `cairo` draws it. Remedy: a record per camera for a path
  with a fill image, or a display's images seeded as the main camera's are (`CairoDrawer._seed_images`).
  Reproducer: `camera_scenes.ImageFillZoomedAfterPainting` rendered with `draw_path="ir_cairo"`.
- **`ir_cairo` raises `render.unable` in cases `cairo` draws.** Among them: a path filled from an image that
  also appears inside a display (above), and a camera with a non-default `rgb_max_val` or pixel dtype. That is
  the path's contract: a frame it can't describe is named, never drawn wrong. Whether such a frame should
  instead fall back to `cairo`, frame by frame, is an open design question for `ir_cairo`.
- **Replacing an engine module's function is not traced.** The draw-reads test sees reads of mobjects, cameras, the
  configuration, the camera's display functions and the files a drawing opens, not which module function a draw
  calls. A scene that replaces one (`camera.py`'s, `vectorized_mobject.py`'s helpers) runs its own code where the
  engine's ran; drawing from the record does not vouch for it, as it does not for a replaced class member.

## The construction caches (`arachne/mobject/construction_caches.py`)

- **An image built from the cache is the image parsing built; CE's is not.** In Manim Community Edition a
  cache hit adds copies of the cached parts, but the image itself never gets parsing's `flip(RIGHT)`, so its
  own `sheen_direction` stays unflipped, and within one process the first of two equal images differs from the
  second. A scene that reads the image's direction (`set_sheen(f, image.get_sheen_direction())`) then draws
  its first render otherwise than its later ones, and a restore that finds the image cached differs from the
  forward run that parsed it. Direction (decided 2026-11-08): a cache must not change what a construction
  builds, and parsing is the documented construction, so a hit turns the image's own direction as parsing's
  flip does: a deliberate break from CE's image cache (`SVGMobject.init_svg_mobject`;
  `tests/timeline/test_image_cache.py`). Frames change only where a scene reads a cached image's own
  direction.
- **The glyph cache is keyed by a number's string alone.** `DecimalNumber._string_to_mob` builds a glyph as
  the first number in the process to need it asked (its class, the `\dots` colour) and hands that out to
  every later one, as CE does. Each execution therefore still finds the construction caches as a fresh process
  (a session) or as the scene's first execution (a render executed again) found them, so two executions of
  one source agree. Remedy, if a scene ever needs it: key the cache by the class and arguments too.
- **Fixed: a class named as another shared its images.** Manim Community Edition keys a cached image by the name of
  the class that parsed it (`SVGMobject.hash_seed`), so a scene's own `class MathTex(MathTex)` whose parse differs
  (an overridden `generate_mobject`) handed its image to the engine's `MathTex` built after it from the same file,
  and took the engine's image when built after that. The key now holds the class itself
  (`arachne/mobject/svg/svg_mobject.py`, tests `tests/module/mobject/svg/test_svg_mobject.py`, the "same-named"
  ones). No two engine classes share a name, so a scene that defines no such class finds every image it found
  before.

## The typesetting cache (`arachne/utils/typeset_cache.py`, `arachne/utils/typeset_fonts.py`)

- **A Tex key knows the files a compile may read only from the outside.** It covers:
  - the whole source, the compilers with their `--version` output, and `dvisvgm --version=yes` (its libraries);
  - for PDF output, `mutool` and `gs`;
  - the digest of the distribution's package database (`tlpkg/texlive.tlpdb` under `kpsewhich`'s
    `TEXMFROOT`);
  - the environment's TeX search variables (`TEXINPUTS` and the other `TEX*`, `*INPUTS` and `*FONTS` names);
  - for XeLaTeX and LuaLaTeX, the system fonts `fontspec` can load: the digest of fontconfig's list (`fc-list`,
    each font's file, index and version, sorted, asked once per process) and `OSFONTDIR`;
  - the working directory, with these files there:
    - every file of a suffix only TeX reads (`.sty .cls .clo .fd .def .ltx .tfm .vf .pfb .pfa .afm .enc .map`),
      whatever its name, so a package loaded in turn (a local `amsbsy.sty` under `amsmath`) or a size option
      file (`size12.clo`) counts;
    - under XeLaTeX and LuaLaTeX, every `.otf`, `.ttf` and `.ttc` (fonts loaded by file name);
    - the `.cfg` of each package and class the source loads (`\usepackage`, `\RequirePackage`,
      `\documentclass`, `\LoadClass`), by name, since `.cfg` names are common outside TeX;
    - each file the source reads through `\input`, `\include`, `\import`/`\subimport` (directory and file),
      `\inputminted` (its file argument), `\includegraphics` (an extensionless name with the usual graphics
      suffixes), `\includesvg`, `\includepdf`, `\includestandalone`, `\lstinputlisting`, `\verbatiminput`,
      `\InputIfFileExists` and `\IfFileExists`.

  Known misses, each a file the compile reads that the key does not cover:
  - a file reached through a directory those variables name, or in the trees `TEXMFHOME` and `TEXMFLOCAL`
    (packages installed outside the distribution's database);
  - a `.cfg`, `.tex` or `.bib` beside the process that a package reads in turn under a name the source does not
    use;
  - `\usepackage`, `\documentclass` and `\RequirePackage` naming a path in a subdirectory;
  - a stream opened for `\read`, and the packages that read data files that way (`datatool`, `pgfplotstable`,
    `csvsimple`);
  - fontspec's `Path=` option, and fonts a process installs after its first XeLaTeX or LuaLaTeX key;
  - `\special{psfile=…}` and other driver specials naming a file;
  - `\graphicspath`, which moves where `\includegraphics` and `\includesvg` look;
  - a brace-less `\input file`, and any file named through a macro rather than a literal argument.

  Where the key cannot see what a compile reads, it names the host (its hostname, `/etc/machine-id` and boot id,
  where it has them; on macOS only the hostname): a distribution with no `texlive.tlpdb`, and XeLaTeX or LuaLaTeX
  where `fc-list` is missing or, on macOS, is not what they load fonts through (XeTeX asks CoreText there).
  Direction: compile with `-recorder` and key each file by the files its `.fls` lists, read on the next lookup (a
  file is kept with the list of what it read). That removes every miss above at once, and is the fix if hosts with
  local TeX trees, or sources that read files beside the process, ever share one directory.
- **The fonts a Text is shaped with are read through Pango's public structs by `ctypes`.** Each span is laid out
  as ManimPango lays it out, and each run's font is read from `PangoItem.analysis.font`. The digest covers the
  font's data as HarfBuzz holds it (the font file, else its tables), cached by description, `head` table and
  size.
  - The field offsets are Pango's public ABI, checked at load on a one-character English layout: its one run's
    item, then its language (an interned pointer, compared with the layout's without following it), before its
    font is followed. Where that check fails, or ManimPango exports none of the symbols, Text keys by the host and
    is not shared across hosts. Each font is held by a reference while its layout is read, so a freed font's
    address never names another.
  - The first Text in a process pays for loading and for hashing each font it uses: about 0.8 s on macOS for
    Latin plus a CJK fallback font, then about 0.1 ms per Text.
- **Contended strings are typeset more than once, and failed compiles leave scratch.**
  - Writers take no lock. Two processes that miss one string at once both compile it, and the later rename
    replaces the earlier file with the same bytes
    (`tests/utils/test_typeset_cache.py::test_a_process_never_reads_an_svg_another_is_still_writing`).
  - A compile that fails keeps its scratch directory, with its log, under `scratch/`, and nothing removes it.

  Owner: the cache's maintainer, before a shared directory is relied on. Direction: remove scratch
  directories older than a day as a directory is opened, and take a lock file per key around a miss if contended
  starts ever cost.
- **Without a typesetting directory, SVGs are parsed as CE parses them, racing.** `SVGMobject.generate_mobject`
  writes the modified SVG to `<name>_.svg` beside the file, parses it and removes it. Two processes loading one
  SVG (an asset shared by renders running at once) remove each other's copy, giving `FileNotFoundError`, or parse
  it half written. A directory the process cannot write to fails too. With `typeset_dir` named, the same bytes
  are parsed from memory
  (`tests/utils/test_typeset_cache.py::test_an_svg_is_parsed_through_no_file_another_process_shares`).
  Direction: parse from memory always, once CE's behaviour stops being the reference for this.

## The session server (`arachne/server/`)

- **A render at another pixel aspect than its session's execution is not checked.** The camera keeps its configured
  `frame_width` and derives `frame_height` from the pixel aspect (`Camera.resize_frame_shape`, fixed dimension
  0): at 854x480 the frame is 7.99375 high against 16:9's 8, so the execution summaries differ in
  `camera.frame_height` (by 0.00625) while mobject geometry, placed by the configuration's frame, does not. A
  render or clip at a quality whose aspect differs from every execution kept answers `self_check: unchecked`
  (`tests/session/test_render.py::test_a_render_with_nothing_like_it_to_check_against_says_so`). Direction:
  compare mobject states in scene units, leaving the camera's frame out, so one execution checks every quality.
- **The store has no disk budget.** `arachne/server/store.py` keeps every manifest, answer and summary it
  writes, under each engine fingerprint it has seen, and never prunes; an engine upgraded leaves the old
  fingerprint's directory behind whole. Direction: a size budget with least-recently-read eviction, and old
  fingerprints removed.
- **One unexplained failure of the unread-answers test under load.**
  `tests/session/test_server.py::test_a_client_that_stops_reading_cannot_hold_the_server` (100 `inspect`s
  sent, none read, on stdio) failed once on a heavily loaded machine and has not failed since; the cause is
  not known. Direction: if it recurs, keep the server's standard error and the exit timing of that run.
- **An in-process session call swaps standard output for the whole process.** `arachne/cli/client.py`'s
  `InProcess.call` runs a request under `contextlib.redirect_stdout(sys.stderr)`, so the scene's prints stay off
  the command's output. That swap is process-wide: another thread printing during the call writes to standard
  error. The CLI is safe, because `asking.ask` captures standard output before it calls, and nothing else calls
  `InProcess`. Direction: route the scene's output through the session's own stream, not `sys.stdout`, before
  any programmatic or multi-threaded caller uses the in-process path. Also, each `InProcess` starts a watchdog
  daemon thread that never ends, since the watchdog has no close; it is harmless for one command but leaves
  one idle thread per in-process use.
- **A server's start is not bounded by its caller's deadline.** `connect_or_start` waits up to `START_S` (60 s)
  for a started server's ready line (`registry._ready_line`), whatever is left of `deadline_s`; the open after it
  then gets only what is left, or `ClientTimeout`. Bounding the wait itself would leave a server that comes ready
  after its caller gave up, unreachable to end, since its pid is known only from its ready line. Direction: give
  the server its caller's deadline at its start (an environment stamp on a clock both share) and have it exit
  unregistered when it comes ready past it; then bound the wait by the deadline.
- **A line's arrival is stamped late while the scene holds the interpreter.** The server's reading thread
  (`serve._reading`) stamps each line as it reads it; a scene running a long C call that keeps the GIL delays that
  read, and the line's deadline starts that much late. Direction: read on a thread that never needs the GIL for
  the stamp (or in a helper process), if a scene's long native calls ever make the delay matter.
- **A forked child of the scene's code outlives its server, holding its lock.** A server's `<pid>.alive` lock is
  non-inheritable across exec (PEP 446) and the engine's subprocesses run with `close_fds`, but a child forked
  without exec by the scene's own code (`os.fork`, `pty.fork`, multiprocessing's "fork" start method, Linux's
  default through 3.13) shares the lock's open file and holds it after the server exits; the server's `os._exit`
  also skips the cleanup that would end leaked multiprocessing workers. Since liveness checks the server's own pid
  first (`registry._serving`), a dead server's entry is forgotten at once all the same; what remains is the leaked
  workers themselves, and a pid reused by another process while the child still holds the lock, which keeps the
  entry until the child ends. Direction: end the scene's children on the way out, and check the entry's pid against
  the lock's holder (or take the lock in a process the scene can't fork from), if a scene that forks long-lived
  children turns up.
- **A session render drawn by workers outlives a server killed outright.** A render with `workers` above 1 runs in
  a process the server starts in a session of its own (`server/render.py`), so its workers are forked away from the
  server's threads and locks. A deadline ends that process's group with the server (`Dispatcher.abandon`), but a
  server killed outright (`SIGKILL`, the host's memory budget) leaves the render running to its end, and its
  directory beside `out` stays. Direction: the render's process checks that its parent is still the server between
  plays and while it waits on its workers, and ends its group when it is not.
- **The reading thread's queue has no bound.** `serve._reading` queues every line read while a request runs, so a
  client flooding lines grows the server's memory without limit. Direction: bound the queue and stop reading a
  channel while it is full, so the flood waits in the socket instead.
- **A server's configuration digest is taken as it registers, not as the engine read its files.**
  `Registration` digests `config_file_paths()` after the engine's configuration was parsed at import, so a file
  edited between the two leaves the server keyed by the edit while it runs under the earlier text. Direction:
  digest the files where `arachne._config` reads them, and key the server by that digest.
- **A server of an earlier version, with no `.alive` lock, is forgotten by a newer registry reader.** Liveness is
  read from `<pid>.alive`, which servers before it never made, so after an upgrade a newer client sweeps a still
  running older server's entry and starts a second server beside it; the older one idles out. Direction: none
  while servers are short-lived; a version field in the entry if mixed versions ever share a registry for long.
- **Polish.** `arachne/server/registry.py`'s module docstring wraps one sentence oddly near line 44, and a
  `.alive-XXXX` temporary file a server left between making its lock and naming it (a crash in that instant) is
  never swept. Direction: rewrap; sweep `.alive-*` files that are old and unlocked.

## Depth on the core (`core/src/depth.rs`)

- **The shared-axis tolerance scales with the widest extent, on every
  axis.** `shared_axis` takes a coordinate as shared when every point lies
  within `PLANAR_TOLERANCE * max(extent, 1)` of the first point's, the
  extent being the widest of the three axes, and it looks for a shared
  axis before a plane. On a primitive millions of units long, that
  tolerance passes real offsets on a short axis. The endpoints
  `[-1e7, 0, -0.005]` and `[1e7, 0, 0.005]` give a tolerance of 0.02, so
  the line keys as the plane z = -0.005, though its y is shared exactly
  and its visible middle sits at z = 0. Seen face on over a sheet at
  z = -0.002 it then draws behind the sheet instead of in front, and with
  the endpoints reversed it keys at z = +0.005 (the offset is the first
  point's). Below extents of about 100 units the tolerance stays under
  1e-7 and nothing shows. Reproducer: `WorldPlane::of_points` on those
  two endpoints returns the plane with normal `[0, 0, 1]` and offset
  -0.005 (rounded to the grid). The tolerance exists because the same
  content reaches the core one ulp apart on different machines. The fix
  belongs with giving the core canonical float inputs, the same bits on
  every machine, after which the test can be exact again; short of that,
  a tolerance against each axis's own extent.

## Configuration (`arachne/_config/utils.py`)

- **A misspelt key in a config file is ignored.** Setting an unknown option from code raises (deliberate break 7:
  as an attribute, an item, in `tempconfig` or a session's configuration), but an unknown key in a `.cfg` file's
  `[CLI]` section is read by nothing and passes silently, as in Manim Community Edition: `vectorise_trusted = False`
  leaves `vectorize_trusted` on. Only the removed options are refused there (`tests/test_config_removed.py`).
  Direction: refuse an unknown `[CLI]` key, naming the nearest option, once the keys that sections legitimately carry
  beside the options (plugins' among them) are listed.

## Vectorized trusted plays (`arachne/timeline/vectorized.py`)

- **A trusted play with a `Succession` is evaluated frame by frame.** A part that begins while the play runs may
  run the scene's code as it begins (`ApplyFunction`'s function, the scene's own `add`), which can change what any
  other part interpolates from then on, so no value of the play is computed ahead. Direction: compute each part's
  values from its own begin, and every other part's again from each event, if the share of render time such plays
  take justifies it.
- **Only straight-path blends and reveals are computed ahead.** Arc and circle paths (`ClockwiseTransform`,
  `CyclicReplace`, `Swap`, `SpinInFromNothing`, any `path_arc`), `Rotate`, `Rotating`, `Write`, `Unwrite`,
  `DrawBorderThenFill`, and mobjects that interpolate their own way (images, point clouds, `ValueTracker`) keep the
  whole play on the frame-by-frame path. An instant between kept ones (a session's `frame(t)`) and the painter's
  terms (`PlayRecord.leaf_terms`) are evaluated by the animations themselves, as without the lever. Direction: the
  same treatment for arc paths, whose formula is CE's `path_along_arc`, once the share they take is measured.

## Render workers (`arachne/renderer/cairo_renderer.py`)

- **A frame the script reads from the camera itself while plays wait for the workers is not one process's.** With
  `render_workers` above 1, a drawn play's frames wait until the scene has run. A frame read through the renderer
  (`update_frame`, `show_frame`, `render`, `get_frame`, `freeze_current_frame`), whenever it comes, draws the render
  in this process from then on, the waiting plays first. A read from the camera does not reach the renderer:
  `camera.get_image()`, `camera.pixel_array`, a mobject drawn into the scene's camera (`capture_mobject`,
  `Mobject.get_image(camera)`) read or draw over a pixel array the waiting plays have not been drawn into, mapped
  around the frame centre of that moment. Reproduced by `CameraImageGot` (`tests/renderer/test_workers.py`, an expected failure). Direction: a
  camera told by its renderer that plays wait, which hands the read to it first, and leaves the record's own draws
  alone.

## Test output

- **The macOS lane's test run prints warnings nobody acts on.** Dependencies' deprecations and invalid escape
  sequences, a measuring test's reports and a graphical test's within-tolerance pixel mismatch fill its warnings
  summary, so a new warning there is easy to miss. Direction: filter or fix the known ones, then fail on new ones.

## Speed: measured and not built

Measured on a sample of scenes, each opened in a session, edited to make its last play 0.5 s longer, and executed
again; "the floor" is the time from the edit to the new record.

- **The deep copies in a play's `begin`.** Taken across every route (`Transform.begin`, `create_starting_mobject`,
  fades, `Write`'s outlines), they are about 11–14% of the floor by the per-scene median, under the bar for a lever of
  their own. Every deep copy, whoever asks for it, is about 20% by the median. Direction: fewer copies, not faster
  ones (see "A faster `Mobject.copy`" below): share values a play only reads instead of copying them.
- **`DrawBorderThenFill` builds its outline twice.** `__init__` builds it (`arachne/animation/creation.py:243`) and
  `begin` builds it again (`:252`), which wastes about 1% of the floor. Direction: build it once, in `begin`, once
  nothing reads the first.
- **Fast-forward of trusted plays.** After their values are vectorized, evaluating trusted plays is about 19% of the
  floor by the per-scene median and 12% pooled. About half of that is the play's `begin`, so a fast-forward that
  still runs `begin` saves little. Not built.
- **A memo of formula construction (`MathTex`, `Tex`) surviving executions.** Formula construction is about 17% of a
  reload; the parse and the layout a memo would skip are about 8% of it, and its net is about 5–6% of the floor
  before the cost of a hit. A hit must hand out a deep copy of what it keeps, and the copy is about 92% of a hit, so
  a hit is only 1.2–1.6x faster than a construction whose image the image cache already holds: about 1.3–3% of the
  floor realized. Not built; a reference implementation exists on a branch. What it found a memo's key must cover,
  beyond the arguments, the template and the image file's content:
  - module constants a construction reads at call time (`SCALE_FACTOR_PER_FONT_POINT`);
  - engine functions changed in place (`__defaults__`, `__code__`), which a check of class members by identity
    misses;
  - which image the image cache holds, not only whether it holds one (see "The image cache");
  - file reads a hit skips that the input watcher may record (the parser's temporary `<stem>_.svg`, through a
    symlink outside the excluded directories);
  - every raw configuration value construction reads (the settings `get_dir` resolves directories from), not only
    the resolved paths.

  A hit also skips the constructor's diagnostics (a parse warning is logged on a miss only), and every mobject a
  construction makes advances its line's origin numbering, temporaries included, so a hit must replay that count.
  Revisit if mobject copies become substantially cheaper.
- **A faster `Mobject.copy` with exactly `copy.deepcopy`'s semantics.** Measured with the copier on and off, as the
  saving on the floor (per-scene median, then pooled):

  | copier | all scenes | narrated scenes | teaching scenes |
  |---|---|---|---|
  | first cut, not fully equivalent | 6.9%, 7.7% | 6.9%, 7.7% | 7.0%, 7.8% |
  | equivalent to `deepcopy` step for step | -0.1%, -0.9% | 0.2%, 0.3% | -1.5%, -1.6% |

  The first cut skipped steps `deepcopy` takes: it did not read the memo before an atomic value, ignored hooks set on
  an instance or changed on a class after its first copy, copied a dict's key before its value, and made the
  keep-alive list eagerly. Restoring every step took the saving to nothing. Reading the memo before every value alone
  is about a third of the first cut's saving; the rest is per-container and per-object call overhead. The equivalent
  copier hands about 0.14% of copied objects to `copy.deepcopy` (paths only), so its narrowed domain is not what cost
  the gain. Ceiling: about 7% of the floor without full equivalence, about 0% with it. Not built; the equivalent
  copier is at commit `5133121a`, unmerged. It would also read private `copy` and `copyreg` internals. Direction:
  fewer copies. A play's `begin` copies (about 11–15% of the floor, above) are where to start.
