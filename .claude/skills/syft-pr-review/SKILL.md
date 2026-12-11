---
name: syft-pr-review
description: Write a review document for a syft pull request. Takes a PR number or URL, reads the diff, and produces a checkbox-structured summary of the flows that changed with the new and changed code under each, the tests, and any code-standards problems in the new code. Use when the user says "review PR 1234", "write me a review doc for <PR link>", or "what changed in this PR".
allowed-tools: Bash(gh:*), Bash(git:*), Bash(cat:*), Bash(sed:*), Bash(grep:*), Bash(rg:*), Bash(mkdir:*), Bash(wc:*), Bash(ls:*), Bash(jq:*), Bash(bash:*), Bash(./.claude/skills/syft-pr-review/prefetch.sh:*), Read, Write, Glob, Grep
---

# Review a syft PR

Write a document a reader finishes in a few minutes and still knows **what changed** and **what was
decided**. Explain the change, and flag where the new code breaks a house standard. Do not hunt for
bugs — that is `/code-review`.

## Input

A PR number or URL. If none was given, ask for it.

## Step 1 — Prefetch, in one call

```bash
./.claude/skills/syft-pr-review/prefetch.sh <N>       # writes /tmp/pr-<N>/
```

It prints an index and writes:

| file                  | what is in it                                                       |
| --------------------- | ------------------------------------------------------------------- |
| `meta.json`           | title, body, author, state, base, head, +/-, file count             |
| `body.md`             | the description, to check its claims against the diff               |
| `files.txt`           | every changed path with its +/-, largest first                      |
| `files-skippable.txt` | lock files, notebooks and generated data — count these, do not read |
| `commits.txt`         | non-merge commits on the head branch that are not in the base       |
| `merges.txt`          | merge commits in that same range                                    |
| `base-check.txt`      | every branch named in the body, and whether it has landed yet       |
| `full.diff`           | the whole diff                                                      |
| `diff-index.txt`      | `path<TAB>per-file diff`; `cat` the chunk you want                  |
| `new-symbols.txt`     | every `def`/`class` the diff adds, with its line number on the head |
| `new-tests.txt`       | every test function and class the diff adds                         |

Read `base-check.txt` first. A branch marked NOT-MERGED is a base that has not landed, so its
commits land with this PR and belong in the document — say so in one sentence at the top and tag
each item with the branch it came from. `commits.txt` is the author's own work.

`new-symbols.txt` is a candidate list, not the answer: it also catches a nested function and a
pre-existing `def` whose signature changed. Confirm each one is really new before you call it new.

**Keep the script in step with this file.** If a step below needs something `/tmp/pr-<N>/` does not
hold — because the skill changed, or because this PR has a shape the script does not cover — add it
to `prefetch.sh` and re-run, rather than running the command by hand. The point of the script is
that one call answers the whole of steps 1 and 2.

## Step 2 — Read the diff, not the description

`cat` the per-file chunks from `diff-index.txt`, source files first, then the places that call them
— that is where the flows are. For tests, read the name and what it asserts, not the whole body.
Say what you skipped, with counts, using `files-skippable.txt`. Open the changed file from the repo
when a diff chunk alone is not enough to describe something correctly.

Check before you write: whether a name is a method or a plain function, whether a folder is really a
package, and whether each claim in `body.md` is still true.

## Step 3 — Write it

Save to `koen/reviews/<N>/summary.md` when a git-ignored `koen/` folder exists, otherwise
`reviews/<N>/summary.md` in the repo root — and say the file is untracked. One folder per PR, so
anything else about that review lands beside the summary later.

Flows come first, because they are why the reader opened the document.

```md
# PR <N> — <title>

`<repo>#<N>` · <author> · <head> → <base> · +<add>/-<del> across <files> files · <state>

<2-4 plain sentences: what this PR does and why.>

**Guidelines, high level:** 🟢 The right classes and functions · 🟢 The right place · 🟢 The right
abstraction · 🟢 Split · 🟠 Size — <why, e.g. two unrelated changes; split X from Y> · 🟢 Justified
complexity

**Guidelines, mid level:** 🟢 User-facing code · 🔴 Error handling — <why> (5.1) · 🟢 State ·
🟢 Function structure · 🟢 Consistency · 🟢 Drive API calls · 🟢 Tests

**Guidelines, low level:** 🟢 Naming · 🟢 Code style

> Read time ~<n> min. Not read: <what, with counts>.

---

- [ ] **1. Flows**

  - [ ] **1.1 <Flow name>** _(new)_
    - [ ] When <trigger>, `A.start()` calls `B.handle()`, which calls `C.save()`.
    - [ ] Decision: we could have done Z; we do A because <reason>.
    - [ ] **New code**
      - [ ] NEW CLASS `Name` — `path/file.py:<line>` — <what it is for>. Built by `A.b()`.
      - [ ] NEW helpers in `path/file.py` — `f()` <does X>, `g()` <does Y>.
    - [ ] **Changed code**
      - [ ] `path/file.py: Class.method()` — previously <did Z>, now <does A>.
      - [ ] DELETED `Class.old()` and `file.py: helper()`, because <reason>.
  - [ ] **1.2 <Flow name>** _(changed)_
    - [ ] When we <do X>, we previously <did Z>. Now <A>.
    - [ ] **New code** — `Name` (1.1.3.1); here it <does Y>.

- [ ] **2. Other new code** — only code no flow uses; usually dropped

- [ ] **3. Other changes** — only changes no flow uses, grouped by theme; usually dropped

- [ ] **4. Tests**

  - [ ] **4.1 NEW `path/test_file.py`** — <n> tests<, and how they are set up, when it is worth a clause>
    - [ ] `test_a()` — <the condition, what runs, and what is then true>
    - [ ] `test_b()` — <the condition, what runs, and what is then true>
  - [ ] **4.2 REWRITTEN `test_c()`** — `path/test_file.py` — now asserts <X> instead of <Y>, because
        <reason>.
  - [ ] **4.3 UPDATED for the new code** — <n> tests across <n> files follow the new
        `Class.method()` signature. Nothing is asserted differently.
  - [ ] Decision: <only when a test settles something a reader would otherwise wonder about>

- [ ] **5. Code standards** — only where the new code breaks one; drop the section when it does not

  - [ ] **5.1** `path/file.py: Class.method()` — <the problem, one line>

- [ ] **6. Blocked on** — drop this section unless something real stops the merge

  - [ ] **6.1** <the problem, and what has to happen before this can go in>

- [ ] **7. Comments for the author** — leave it empty; the review UI writes into it
```

Number the sections that survive in order. The comments section is always last, and always there.

### What counts as a code-standards problem

The standards are in `dev-guidelines/guidelines.md`. Read it before you write this section, and flag
new code that breaks one of its rules.

Judge only the lines this PR touched. Do not review the code around them, and do not turn this into
a second review. Name the file and the `Class.method()` or `file.py: function()`, keep each to one
line, and write nothing when there is nothing wrong. For two functions that do the same work, name
the pair and what they share. An import inside a function that breaks a circular import is allowed,
but still gets one short note. Say a naming problem as a plain sentence and stop there:
`test_no_hint_when_the_do_owns_none_of_the_jobs() violates the no-filler rule, rename to
test_no_hint_when_do_owns_no_jobs()`

### The guidelines in the summary

Under the summary sentences, rate the PR against `dev-guidelines/guidelines.md` in three short
paragraphs, one per level. They are plain text, not checkboxes. Give each guideline 🟢 when the
PR follows it, 🟠 when it partly does, and 🔴 when it breaks it. After a 🟠 or 🔴, say why in a few
words and point to its bullet in the Code standards section by number, when it has one. Rate Split and Size against the PR size rule of the High level
section, and each other guideline against the rule or section of the same name.

## Rules

- [ ] **Every bullet is a checkbox**, at every depth.
- [ ] **Scannable, not prose.** Keep a bullet to two or three lines. When a bullet reaches for a
      semicolon to join items, or repeats the same shape three times over, those items are separate
      child bullets. The reader is looking for one thing, not reading front to back.
- [ ] **Length and position follow the code.** Word count and placement are both claims about how
      much something matters, so a ten-line class gets a few words, not five bullets. Group small
      related additions under one bullet. Collect mechanical cleanups — a moved import, a renamed
      local, a deleted comment — into one short note at the end of the theme they belong to, never a
      bullet of their own.
- [ ] **Code sits under the flow that uses it, said once.** Describe a class or function in full
      under the first flow that uses it; a later flow gets one bullet naming it and its number. When
      parts of one class serve different flows, split them over those flows. The "Other" sections hold
      only code no flow uses. Tests belong only in the tests section.
- [ ] **One test, one bullet, nested under its file.** The file gets the parent bullet with the
      count, each test a child bullet. Do not walk through test bodies.
- [ ] **A test bullet carries its own context.** One sentence naming the condition, what runs, and
      what is then true — the reader has only that line. Write _if a job list holds no unique name,
      the hint under the table renders a position instead of a name_, not _with no unique name left,
      the hint gives a position_. Give the minimum that makes it stand up, not the whole setup.
- [ ] **Tests, in proportion.** Collapse tests that only follow the new code — a changed call, a
      rebuilt fixture — into a single bullet with a count, since nothing is asserted differently.
      Give a bullet of its own to a test whose meaning actually changed, and say why.
- [ ] **Standards: new code only.** Flag a standards problem only in lines this PR touched, and
      only when there is one. Never audit the surrounding code.
- [ ] **No question list.** A reviewer can ask their own questions, so do not collect them. Only
      name something that genuinely blocks the merge, and leave that section out when nothing does.
- [ ] **Plain words.** Explain any term you have to use. Do not write "on the wire" (say _sent over
      the network_), "opaque", "envelope", "surface", "inert" or "residual".
- [ ] **Every bullet stands alone.** A reader three levels deep must not need the bullet above it. A
      theme heading is a filing label, not context: "B — Errors that name both sides" says nothing
      about what raises the error or who the two sides are, so every bullet under it names its own
      subject.
- [ ] **Name both sides.** Never just "a version mismatch" — say which versions, held by whom, and
      compared against what: this client against the peer's version file, the local folder against the
      copy on Drive, one protocol against another. The same goes for any comparison or hand-off.
- [ ] **Qualify every name.** `Class.method()` for a method, `file.py: function()` for a plain
      function. Never a bare `_helper()` — the reader will guess the wrong owner.
- [ ] **Say who calls whom, and when it runs.** "`A.b()` calls `c.py: d()`", not "`A.b()` → `d()`".
- [ ] **Before and after, everywhere:** _When we do X, we previously did Z. Now we do A._
- [ ] **Say what was decided** — the alternative and why it lost — not only what changed. Only for
      decisions that change how someone reads the code; skip the rest.
- [ ] **Budget reading time:** roughly 40 bullets for a normal PR, 120 for a very large one.
- [ ] Do not repeat the PR description. If your text matches it, you read the wrong thing.
- [ ] **Number every section and subsection**, `**<N>.<M> <label>**`, in every section and to the
      same depth as the template shows. Deeper bullets are not numbered — the review UI numbers them
      by position (the first bullet under 1.1 is 1.1.1), so an explicit number there would clash.
      This is what lets a comment say which bullet it is about.
- [ ] Cross-reference by number, e.g. `(Flow 1.2)` or `(1.1.2)`. Links such as `[x](#slug)` do not
      work: GitHub gives headings no `id` inside a comment, so there is nothing to point at.

## Finally

Print the file path and a short spoken summary. Do not paste the document back.

Offer to post it as a PR comment. If the user agrees, post a **new** comment — never edit an
existing one, because editing discards any checkboxes they have already ticked. Their ticks can be
recovered from `userContentEdits` in the GraphQL API, but only before the history is trimmed.
