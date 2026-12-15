# awrun — dynamic priority for the runs you actually control

<!-- aither-header:start GENERATED from the ecosystem registry. Edits here are overwritten; change the registry instead. -->

**[Docs](https://aitherium.github.io/awrun/)**  ·  [Source](https://github.com/Aitherium/awrun)  ·  `pip install awrun`  ·  [The Aither World](https://aitherium.github.io/)

> **The Aither World** is an operating system for agents — a Linux you can hand to one, the runtimes it works in, and the tools it works with. [awnix](https://github.com/Aitherium/awnix) is the Linux underneath it; **awrun** is one of its 75 bricks — each installs on its own, runs offline, and needs no account. 22 more are in development and 4 are planned.
>
> **Start here:** Queue two runs at different priorities and watch the urgent one overtake.

<!-- aither-header:end -->

GitHub Actions' self-hosted runner queue is FIFO-per-label, opaque, and
un-reprioritizable — there is no API to say "run this one next." That is a
hard platform limit, not a bug. What that limit produces in practice is a
"belt-fed machine gun": everything fires in arrival order, and a low-value
build queued a minute earlier blocks a high-value one indefinitely, with no
lever to move it up.

`awrun` does not try to reprioritize GitHub's own queue for other people's
pushes — it can't, and claiming otherwise would be a lie. What it delivers,
completely and correctly, is dynamic priority over the class of run that
actually matters most: work submitted *through it* — agentic/ADK runs
end-to-end (no GitHub Actions involvement at all), and ad-hoc
`workflow_dispatch` CI builds, so the order in which *we* fire them is
finally something a human or an agent can steer while it's in flight.

```bash
pip install awrun
```

Python 3.10+. No hard dependencies for the core queue.

## What it is

A durable, cross-process priority queue (`store.py`) plus a CLI (`cli.py`)
and a dispatch loop (`dispatcher.py`). Modeled directly on
`awdk/adk/decisions/store.py` — one JSON file per item, atomic
`os.replace()` writes — with one deliberate improvement: claiming an item is
an `os.rename()` between status directories (`queued/` → `claimed/` → ...),
which is a genuine cross-process mutex with no lock file needed, rather than
a Python `threading.RLock()` that only protects one process.

```bash
awrun submit --kind agent --task "verify the fix" --priority 5
awrun submit --kind ci --workflow product-images.yml --ref develop \
  --field images=gargbot --field push=true --priority 8
awrun queue                       # highest priority first, oldest breaks ties
awrun bump r-7f3a9c2e --priority 10   # the literal missing feature
awrun cancel r-7f3a9c2e
awrun status r-7f3a9c2e
```

### A swarm of small models on hosted runners

```bash
awrun swarm submit tasks.json --size 4B --run   # dispatch, wait, collect the report
awrun swarm result r-7f3a9c2e                   # read it again: verdicts, answers, tokens/s
```

`tasks.json` is a list of single, narrowly scoped questions, each about ONE public
repository (`{"id", "goal", "repo": "owner/name", "check": "<regex>", "fetch": ["issues"]}`).
Every task gets its own hosted CI job (`.github/workflows/bonsai-swarm.yml`): the job
clones the repository, serves a 2B-9B Bonsai 2 model on the runner's CPU and runs
`awrun/swarm.py`, a loop with read-only file tools and a step budget. The jobs hold no
secret and never call back: the queue pulls the `swarm-report` artifact with the `gh`
login it dispatched with, and the run is `done` when the report is on local disk. Any
`ci` run can do the same with `submit --kind ci --collect <artifact>`, provided its
workflow shows the `awrun_id` input in `run-name`.

`AITHER_AWRUN_DIR` overrides the store location (default
`~/.aither/awrun/`) — set it in tests and for per-tenant isolation.

### Swarm10K / Swarm100K / Awzeal MicroSec (Zero-Libc Security Agents)

The same hosted-runner fan-out pattern powers **Awzeal MicroSec** — a freestanding,
zero-libc C11 security triage micro-agent (`microsec/awzeal_microsec.c`, 29,202 bytes)
that compiles to a **13,466-byte `wasm32`** module or a **14,856-byte static `x86_64` ELF**
with zero dynamic libraries (`PT_INTERP: none`, `PT_DYNAMIC: none`), scaling from **11,068
parallel agents (Swarm10K)** across 20 shards to **105,000 isolated agents (Swarm100K)**
across 4 execution planes (Cloudflare Edge WASM, 50-shard GitHub Actions ELF, browser Web
Worker grid, and local sovereign silicon) with Merkle-sealed cryptographic receipts.

- **Interactive 105,000-Agent Swarm100K Explorer:** [swarm100k.agentvs.ai](https://swarm100k.agentvs.ai/) · [Public 50-Shard GHA Run `#49527253768` (51/51 GREEN)](https://github.com/Aitherium/awrun/actions/runs/49527253768)
- **Reproducible 7-Pillar Head-to-Head Benchmark (`Z1` vs `B1` vs `B2`):** [agentvs.ai/secbench](https://agentvs.ai/secbench)
- **Interactive 11,068-Agent Swarm10K Receipts Explorer & Microsite:** [swarm10k.agentvs.ai](https://swarm10k.agentvs.ai/) · [swarm10k.a30.run](https://swarm10k.a30.run/) · [a30.sh/microsec](https://a30.sh/microsec)
- **Public Swarm10K GitHub Actions Run Proof (`#47960898340`, 100% GREEN):** [github.com/Aitherium/awrun/actions/runs/47960898340](https://github.com/Aitherium/awrun/actions/runs/47960898340)
- **Engineering Deep Dive:** [From 11,068 Zero-Libc Agents to Autonomous SOC and ShadowBroker](https://blog.aitherium.com/blog/from-11068-zero-libc-agents-to-autonomous-soc-and-shadowbroker)
- **Hugging Face Binaries, Receipts Dataset & Flagship 128E Model:** [Aitherium/awzeal-microsec](https://huggingface.co/Aitherium/awzeal-microsec) · [Aitherium/awzeal-microsec-11068-receipts](https://huggingface.co/datasets/Aitherium/awzeal-microsec-11068-receipts) · [AitherZeal-35B-v2-128E-PTQ1_0-MoTE.gguf](https://huggingface.co/Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE)
- **Live ShadowBroker OSINT Swarm:** [shadowbroker.aitherium.com](https://shadowbroker.aitherium.com/)
- **Signed Patch & Playbook ToolPacks (`awpatch` & `microsec_playbook`):** [github.com/Aitherium/awpack](https://github.com/Aitherium/awpack)
- **Parallel 4-OEM `awnix-hw` Driver Packager Swarm (`#49527733426`, 5/5 GREEN):** [github.com/Aitherium/awnix/actions/runs/49527733426](https://github.com/Aitherium/awnix/actions/runs/49527733426)

Build both freestanding zero-libc binaries directly from `microsec/awzeal_microsec.c`:

```bash
# Static zero-libc x86_64 ELF (14,856 B — zero PT_INTERP / PT_DYNAMIC)
clang -Os -ffreestanding -fno-builtin -nostdlib -static -ffunction-sections -fdata-sections \
  -Wl,--gc-sections -Wl,--strip-all -Wl,--build-id=none \
  microsec/awzeal_microsec.c -o awzeal_microsec

# Freestanding wasm32 module (13,466 B)
clang --target=wasm32 -Os -ffreestanding -fno-builtin -nostdlib -Wl,--no-entry \
  -Wl,--gc-sections -Wl,--strip-all \
  microsec/awzeal_microsec.c -o awzeal_microsec.wasm
```

## Deploying agents: `deploy`, `ps`, `rm`

A run ends; a deployment is a standing agent that keeps existing until someone
takes it down. awrun records deployments next to the run queue (one JSON file
each under `<awrun dir>/deployments/`) and never touches the queue's status
directories. The ACT belongs to a host-registered backend
(`plugins.AGENT_DEPLOYER`); awrun ships no deployer of its own.

```bash
awrun deploy atlas --dry-run          # print what would be created; calls nothing
awrun deploy atlas --target managed   # prints the plan, then deploys and records d-xxxxxxxx
awrun deploy atlas --target local     # resolve + compile on this host, nothing remote
awrun ps                              # every deployment; status marked (live) only when probed
awrun ps --all --json                 # include removed ones, machine-readable
awrun rm d-xxxxxxxx --yes             # tear down via the backend's own teardown
```

- `deploy` acts by default and prints exactly what it creates first; `--dry-run`
  never resolves or calls a backend. With no backend registered it exits 2 and
  says why. A backend refusal (for example no credential) still writes a
  `failed` record, with the backend's guidance, so `ps` shows the attempt.
- `ps` labels every status with its source. A backend that cannot probe the
  remote side, or no backend at all, yields `last-known`, never a guess.
- `rm` refuses without `--yes`. If the backend has no teardown for that
  record, awrun marks its own record removed and prints
  `REMOTE NOT TOUCHED` with the handle that still exists. It never reports a
  teardown that did not happen.

A host registers a backend with
`plugins.register(plugins.AGENT_DEPLOYER, factory)`, or points
`AWRUN_DEPLOYER_PLUGIN` at a Python file exposing `agent_deployer()`. The
backend shape (`deploy`, optional `status`, optional `teardown`) is documented
in `awrun/deploy.py`.

## What it is not

Not a new daemon. `decisions/store.py` already proves a durable, pollable,
cross-process queue doesn't need one — `awrun dispatch` (via
`awrun.dispatcher`) runs as a scheduled task or a one-shot `--once`
invocation, matching the scheduled-routine pattern of the platform it came from.

Not a replacement for required PR-gate CI, which stays on GitHub Actions'
native triggers. `awrun` targets ad-hoc dispatches only.

## What it dispatches, as shipped

All 13 kinds below are implemented, routed and self-tested. Dispatch is
priority-first ACROSS kinds, not per-kind — the whole point is one queue an
urgent item can jump.

| kind | what it runs |
|---|---|
| `agent` | `adk chat <agent> "<task>"` |
| `ci` | `gh workflow run <workflow> --ref <ref> -f k=v...` |
| `comet-deploy` | a POST to AitherComet's `/deploy`, tenant-scoped and cost-gated |
| `render` | host-registered: a media render; the renderer passes its own `run_fns=` |
| `artpack` | host-registered: a character art pack bake |
| `solve` | host-registered: a problem-solving session |
| `blender-frame` | host-registered: one frame range of a Blender proof for one named render host |
| `flow` | a journaled workflow in a child process; resumes by replay |
| `tunnel` | host-registered: expose or retire a public hostname on a plane (tunnel/pages/worker); submit is authz-gated like `comet-deploy` |
| `lab-run` | start a registered experiment through the lab service; spend-gated at submit like `comet-deploy` |
| `node-op` | host-registered: provision, recover or check models on an owner mesh node behind a memory admission check; submit is authz-gated (`AWRUN_NODE_OP_OPERATORS`) |
| `screen` | local `awscreen` crop-inspection batch (manifest of crop files under the local awrun root, concurrency-capped) |
| `eval` | host-registered: one agent-eval sweep (`agent_ruler.py --arm A --suites S`) |

> This section used to say `kind=agent` dispatch only, and list `kind=ci` among
> "the next phases", while ci was implemented, routed and covered by a
> self-test. That cost a real one: a release sat queued behind a saturated
> runner pool and nobody reached for awrun, because the README said the feature
> did not exist yet. **A capability documented as unbuilt is unbuilt in
> practice** — nobody calls it, so nothing exercises it, so nobody notices it
> works. A repo-side check now asserts this section against the dispatcher's
> own routing table, so it cannot drift back.

### Gated kinds without a terminal: the owner approves on the platform

A gated kind (`comet-deploy`, `tunnel`, `lab-run`, `node-op`) also accepts an owner's
approval decided on an AitherOS platform (Genesis `/api/v1/agent-approvals`): the owner
reads the exact runs and approves in a browser with a passkey or authenticator app, and
the submit spends that approval once, on exactly those runs.

```bash
# ask, notify, wait, then queue -- uses the awiam session instead when one authorizes
awrun submit --kind node-op --spec-json '[{"node":"a","action":"secret-status"},
                                          {"node":"b","action":"secret-status"}]' \
      --ask-owner "read which secret pair each node holds"
# spend an approval somebody already asked for (or set AWRUN_APPROVAL_ID)
awrun submit --kind node-op --spec-json '{"node":"a","action":"secret-status"}' \
      --approval apr-0123456789abcdef
```

The approval is bound to `awrun:<kind>` and to the sha256 of a text built only from the
runs and their queue options (one readable line each, then their canonical JSON); one
key different is another digest and is refused. A JSON list is one batch: one approval,
one consume. The decider must be the account that asked (the owner approving his own ask
from a passkey session) or be named in `AWRUN_APPROVERS`; that is checked before the
approval is spent. Both calls carry the operator's own platform bearer
(`AWRUN_APPROVAL_BEARER`, else `~/.aither/session-bearer`) through the platform's MCP
gateway (as its service registry resolves it; the gateway's `approval_*` tools forward
that bearer to Genesis, which is not published to a host outside the fleet); no environment variable can name another URL (`AWRUN_APPROVAL_URL` is
refused), and redirects are never followed. What grants is the receipt
Genesis SIGNS for the spend (Ed25519, the platform attestation key), verified against
the public key pinned in the file named by `AWSTORAGE_ATTEST_PUBKEY_FILE`: for this
approval, action, payload and decider, signed within five minutes, and never spent
twice on this host (`pip install 'awrun[approval]'`). Every failure is a
refusal; the human who decided is the audited subject. `AWRUN_APPROVAL_ID` is read by
`submit` only, so `apply` and dry runs never spend an approval.

## Stateful runs: suspend, resume, move

A run can be parked and continued. It keeps its id, priority and age.

```bash
awrun suspend r-7f3a9c2e      # queued: parked now. running: its runner is asked to stop
awrun resume  r-7f3a9c2e      # back in the queue, where it was
```

`--kind flow` is where this pays. A flow is a journaled workflow, and the run id
is the journal id, so a resumed flow **replays the calls it already made instead
of making them again**. Measured by this package's own test, which stops a real
child process mid-workflow: of four model calls, the two that had finished were
made exactly once across suspend and resume; only the call that was in flight
when the run stopped was repeated.

```bash
awrun submit --kind flow --script research.py --name nightly-research   --lineage goal=G-42 --lineage expedition=exp-7 --priority 5
```

Replay trusts the journal, so the journal is digested at suspend and checked at
resume: one that changed while parked is refused, not replayed.

A suspended run can also leave the machine. `awrun export` bundles the run and
its journal and closes the local copy; `awrun import` lands it **suspended** on
another queue under the same id. Import verifies before it unpacks -- against
the digest the exporter printed, or against the exporter's public signing key --
and refuses a bundle offered with neither.

## Declarative: `awrun apply`

```yaml
apiVersion: awrun/v1
kind: Run
metadata:
  name: nightly-research
  lineage: {goal: G-42, intent: keep-the-index-fresh}
spec:
  kind: flow
  priority: 5
  limits: {timeout_s: 3600, cpus: 2, memory_mb: 4096}
  egress: {hosts: [pypi.org, "*.githubusercontent.com"], proxy: "http://10.89.0.1:3128", network: jail}
  isolation: {mode: container, image: "ghcr.io/you/agent:1"}
  run: {script: research.py}
```

`awrun apply -f runs.yaml` converges the queue on the manifest, by name. Applying
it twice is a no-op (`unchanged`); a new priority is `configured`; a new spec is
`replaced`; every document is validated before any is written. `apply` goes
through the same authorization as `submit` -- it cannot queue what `submit`
refuses. JSON manifests need nothing; YAML needs `pip install 'awrun[yaml]'`.

## Confinement that fails closed

`limits` and `egress` are promises, so a run whose runner cannot keep them is
**failed before it starts -- never run unconfined**. `timeout_s` is enforced on
any local run. `cpus`, `memory_mb` and `egress` need `isolation: container`
(capabilities dropped, no new privileges). `egress.hosts: []` means no network
at all. A non-empty allowlist places the run on an INTERNAL container network
whose only exit is `awrun egress-proxy`, and awrun asks the runtime whether that
network really is internal before it starts anything:

```bash
awrun egress-proxy --listen 10.89.0.1:3128 --allow pypi.org --allow '*.githubusercontent.com'
```

The proxy matches the name the client asked for, before any lookup; a listed
host opens ports 80 and 443 only; every denial is logged.

## Who did what

`lineage` records why a run exists (`intent`, `goal`, `expedition`, `flow`,
`plan`, `notebook`, `parent_run`); `awrun queue --lineage goal=G-42` answers
"what is running for this goal". Suspend, resume, cancel, apply, export and
import are written to a hash-chained audit trail **before** they happen. Set
`AWRUN_LIFECYCLE_OPERATORS` and they also need a resolved identity session on
that list; set `AWRUN_AUDIT_REQUIRED=1` and a change that cannot be recorded does
not happen. `pip install 'awrun[governed]'`.

## Verification

```bash
python -m pytest tests/
python -m awrun.cli self-test
python -m awrun.dispatcher --self-test
```

<!-- aither-ecosystem:start GENERATED from the ecosystem registry. Edits here are overwritten; change the registry instead. -->

## The aw family

Standalone tools that share one idea: **replace something you would otherwise have to _trust_ with something you can _check_.**

Each installs on its own, works offline, and needs no account.

| | instead of trusting | you check |
|---|---|---|
| [awdk](https://github.com/Aitherium/awdk) | a framework's idea of how your agents should run | one loop you can read, pointed at a backend you already pay for |
| [awskills](https://github.com/Aitherium/awskills) | that an agent knows your procedure | the procedure written down, versioned, and loadable by any agent |
| [awpack](https://github.com/Aitherium/awpack) | that the pack you want shipped inside somebody's SDK, under whatever licence that SDK happens to carry | the pack as its own versioned artifact, with its own licence, that any agent runtime can install |
| [awm](https://github.com/Aitherium/awm) | that memory stayed in its lane | tenant:user:project scopes, so a write cannot cross a boundary |
| [awdesk](https://github.com/Aitherium/awdesk) | that the agent is somewhere behind a browser tab | a tray icon, a face on your desktop, and the decision card that pops when it needs you |
| [awnode](https://github.com/Aitherium/awnode) | a vendor's cloud with every prompt | a local gateway routing to backends you chose |
| [awgraph](https://github.com/Aitherium/awgraph) | that grep found everything | an AST + tree-sitter call graph an agent can traverse |
| [awgit](https://github.com/Aitherium/awgit) | that no one else is editing this file | a lease, refused at commit time if you do not hold it |
| [awdelphi](https://github.com/Aitherium/awdelphi) | one agent's confident take on a decision | the round trace, the anonymity, and who dissents |
| [awclassify](https://github.com/Aitherium/awclassify) | a filename, a folder, or whoever last touched it | doc_type, visibility, audience and topics, with the evidence lines that decided each |
| [awdecide](https://github.com/Aitherium/awdecide) | a hosted classifier's probability that never learns whether it was right | the decision, its probability, and the calibration curve from your own resolved outcomes |
| [awtoll](https://github.com/Aitherium/awtoll) | that your tooling is saving you context | the measured token cost of each tool call, and what the alternative cost |
| [awseal](https://github.com/Aitherium/awseal) | that the artifact came from who you think | an Ed25519 seal — the key that verifies is not the key that forges |
| [awshare](https://github.com/Aitherium/awshare) | that the download is intact | content-addressed bundles, verified on fetch |
| [awspace](https://github.com/Aitherium/awspace) | a hosted platform to own your org card and Space runtime | a P-256 signed space.json served straight from your own GitHub Pages repo |
| [awsuite](https://github.com/Aitherium/awsuite) | that an agent holding your mailbox will not send on its own | every send, draft, upload and create returns a dry-run until confirm is true |
| [awpermit](https://github.com/Aitherium/awpermit) | that an admitted agent will only do what its owner meant | an Ed25519 permit naming the agent, the principal, the door, the actions and the cap |
| [awnest](https://github.com/Aitherium/awnest) | that there is a person on the other end | a verdict with evidence, where "we could not tell" is not "yes" |
| [awrena](https://github.com/Aitherium/awrena) | a leaderboard someone can edit, and votes nobody counted | a scored duel with both answers kept, and a result bound to them |
| [awnboard](https://github.com/Aitherium/awnboard) | a share link anyone who sees it can use | an invitation addressed to one person, for one gate, revocable |
| [awnix](https://github.com/Aitherium/awnix) | that the box is what you left it as | an immutable image you built, with atomic rollback |
| [awrecover](https://github.com/Aitherium/awrecover) | that the restore worked | a restore that fully lands or does not land at all |
| [awstorage](https://github.com/Aitherium/awstorage) | a du you ran last month, and a peers file that says 3 TB free | an inventory snapshot per node with a diff since the last one, and each tree classified re-fetchable or not |
| [awrelay](https://github.com/Aitherium/awrelay) | a SaaS in the middle of your agents | findings, alerts and coordination over your own transport |
| [awask](https://github.com/Aitherium/awask) | that anyone read the paragraph where you asked | the ask itself, with a button that steers the session that raised it |
| [awmail](https://github.com/Aitherium/awmail) | a mailbox somebody else can read | mail your agents send and receive over your own server |
| [awdiscord](https://github.com/Aitherium/awdiscord) | a self-bot on someone's account, or a bot that acts without asking | slash commands, rate limits, and approval buttons only your operators can press |
| [awswarm](https://github.com/Aitherium/awswarm) | that a model either fits your GPU or it doesn't run at all | a placement plan and an acquisition-probability estimate before you spend on a run |
| [awfind](https://github.com/Aitherium/awfind) | one vendor's idea of the web | results from whichever providers you configured |
| [awbrowse](https://github.com/Aitherium/awbrowse) | that the page said what you were told | the render, the DOM and the requests it made |
| [awvoice](https://github.com/Aitherium/awvoice) | that a cloud vendor may hold your audio | a transcript and a wav from a service you host |
| [awvision](https://github.com/Aitherium/awvision) | a filename and a caption somebody wrote | what a model actually reports about the pixels |
| [awscreen](https://github.com/Aitherium/awscreen) | a selector that was true when the page was written | the elements actually rendered, by what they look like |
| [awbeads](https://github.com/Aitherium/awbeads) | that a layout your users built survives the next deploy | the arrangement as data you can read back, diff, and hand to another surface |
| [awsprite](https://github.com/Aitherium/awsprite) | a chatbot with a face that resets every session | a knowledge base you can list, edit, and watch shape what it becomes |
| [awbonsai](https://github.com/Aitherium/awbonsai) | that inference always means a request left the machine | a WebGPU model answering on the tab's own GPU, with a consent record logged before it ever loaded |
| [awasp](https://github.com/Aitherium/awasp) | that a loader which works on a laptop will work on a phone | the peak bytes in flight, and a refusal issued before the first range GET |
| [gawbbonet](https://github.com/Aitherium/gawbbonet) | the model to keep a 300-message campaign coherent by itself | campaign facts recalled from scoped memory you can list and edit |
| [aitherkvcache](https://github.com/Aitherium/aitherkvcache) | a vendor's quantisation defaults | sub-byte KV cache kernels you can benchmark yourself |
| [awrtifact](https://github.com/Aitherium/awrtifact) | a hand-rolled split script and a hand-edited worker manifest | byte-verified parts in a release, served with Range + CORS, sizes asserted by a live gate |
| [AitherZero](https://github.com/Aitherium/AitherZero) | a pile of scripts nobody has numbered | numbered, discoverable automation with declarative playbooks |
| [awcopilot](https://github.com/Aitherium/awcopilot) | what a page tells your browser to do | a federated search and desktop bridge you host |
| [awreason](https://github.com/Aitherium/awreason) | a confident paragraph | the phases it went through, and every tool call it made to get there |
| [awrecurse](https://github.com/Aitherium/awrecurse) | that everything you pasted in was actually read | which slices it opened, and what it concluded from each |
| [awprism](https://github.com/Aitherium/awprism) | the first explanation that fits | the ranked alternatives, and the observation that separates them |
| [awrepl](https://github.com/Aitherium/awrepl) | what the agent believes the value is | the value, printed from the live session |
| [awreport](https://github.com/Aitherium/awreport) | that the report you pasted carried no token in it | a redacted report, and the duplicate it merged into instead of filing twice |
| [awresearch](https://github.com/Aitherium/awresearch) | a summary of pages nobody opened | every claim against the source it came from |
| [awfocus](https://github.com/Aitherium/awfocus) | twelve terminal tabs and a bad memory | one command that names every session, finds any transcript, and opens or steers the one you want |
| [awgym](https://github.com/Aitherium/awgym) | that a world model learned anything from the games it saw | transitions captured from real play, fed back, and the retrodiction score falling on grids it never saw |
| [awpredict](https://github.com/Aitherium/awpredict) | a model because it trained without erroring | its prediction against a self-updating lookup, on the rows that are actually novel |
| [awevolve](https://github.com/Aitherium/awevolve) | that your optimisation loop is finding anything | every version it kept, the score that version earned, and the edit that produced it |
| [awsh](https://github.com/Aitherium/awsh) | that you already know the name of the command | what it decided your line meant, before it acts on it |
| [awmine](https://github.com/Aitherium/awmine) | that a session's lesson survived the session | a row per outcome, a candidate per lesson, and the transcript line each one came from |
| [awrise](https://github.com/Aitherium/awrise) | that a scheduled agent ran at all, and ran exactly once | a durable record of every wake -- fired, skipped, overlapped or timed out -- each with its reason |
| [awkno](https://github.com/Aitherium/awkno) | that the docs site is up, or that you remember the family | the whole ecosystem in your terminal, with no network at all |
| [awwall](https://github.com/Aitherium/awwall) | that a service only talks to the hosts you think it talks to | an explicit egress allowlist, where a denial names the rule that denied it |
| [awembed](https://github.com/Aitherium/awembed) | a general-purpose embedder that has never seen your code | a held-out split of whole directories, scored teacher vs student vs int8 |
| [awtax](https://github.com/Aitherium/awtax) | a closed tax app's sealed file you can never read again | a plain, provider-neutral schema of every figure, with the page it came from |
| [awsettings](https://github.com/Aitherium/awsettings) | that you will remember to re-approve the same thing on every box you work from | one profile, unioned rather than overwritten, with the credentials left behind |
| [awavatar](https://github.com/Aitherium/awavatar) | a cloud 3D vendor's opaque task id | a manifest with a sha256, a licence and a rig-audit verdict per file |
| [awcode](https://github.com/Aitherium/awcode) | a heavy Electron editor locked to a cloud vendor's telemetry and paid autocomplete | a native Rust GPUI binary running Open VSX extensions with local router priority headers, $0 sovereign fusion policy, and typed Six Pillars telemetry |

[**awnix**](https://github.com/Aitherium/awnix) is the ground floor — A Linux you can hand to an agent — immutable x86_64 & ARM64 (aarch64) base, capabilities included.

## The Aitherium ecosystem

Every repository here is public. Each publishes an `aither-manifest.json` beside its page, so any surface can read every sibling's — the network is browsable from any node in it.

| repo | what it is | pages |
|---|---|---|
| [awdk](https://github.com/Aitherium/awdk) | Build AI agent fleets — 3 lines, any backend, local or cloud | [docs](https://aitherium.github.io/awdk/) |
| [awskills](https://github.com/Aitherium/awskills) | Portable agent skills — self-contained procedures an agent loads on demand | [docs](https://aitherium.github.io/awskills/) |
| [awpack](https://github.com/Aitherium/awpack) | First-party agent packs — the ones we build, versioned and installable on their own | [docs](https://aitherium.github.io/awpack/) |
| [awm](https://github.com/Aitherium/awm) | A portable, scoped agent memory | [docs](https://aitherium.github.io/awm/) |
| [awdesk](https://github.com/Aitherium/awdesk) | Aither World Desk -- the desktop body of AitherOS Online: tray, avatars, decision cards, the Living Desktop as an overlay | [docs](https://aitherium.github.io/awdesk/) |
| [awnode](https://github.com/Aitherium/awnode) | A lightweight local gateway — bridges your apps to the AI backends you chose | [docs](https://aitherium.github.io/awnode/) |
| **awrun** _(you are here)_ | A priority-aware queue and dispatcher for agentic runs and ad-hoc CI builds. It also judges whether the runner pool is big enough for the queue it is draining, and can ask a host to grow it -- reserving capacity is zero-sum, so a saturated pool needs more of it, not a different share of it | [docs](https://aitherium.github.io/awrun/) |
| [awpool](https://github.com/Aitherium/awpool) | The free half of the elastic work pool: dispatches public-safe work onto the free GitHub-hosted runners of the public aw* mirrors, so their idle CI minutes become compute. awrun remains the paid/self-hosted lane; this is its free twin | [docs](https://aitherium.github.io/awpool/) |
| [awedgerunner](https://github.com/Aitherium/awedgerunner) | Run agent and CI work on edge runners nobody has to rack -- a volunteer's idle GPU, a phone on your own mesh, an edge worker, a free or spot CI runner -- under a lease with a hard budget cap, a named payer and an expiry | [docs](https://aitherium.github.io/awedgerunner/) |
| [awgraph](https://github.com/Aitherium/awgraph) | A semantic code graph for agents — AST + tree-sitter, call graphs | [docs](https://aitherium.github.io/awgraph/) |
| [awgit](https://github.com/Aitherium/awgit) | Semantic version control on top of git — edit-ops and leases | [docs](https://aitherium.github.io/awgit/) |
| [awdelphi](https://github.com/Aitherium/awdelphi) | Anonymous multi-round expert panels — a converged answer with a trace | [docs](https://aitherium.github.io/awdelphi/) |
| [awclassify](https://github.com/Aitherium/awclassify) | Classify any document -- what it is, who may read it, who it is for, what it is about | [docs](https://aitherium.github.io/awclassify/) |
| [awdecide](https://github.com/Aitherium/awdecide) | One typed-decision contract -- choice / score / bool with a probability -- over a ladder of backends you already run (rules, tiny local models, an LLM's logprobs), fail-closed, with a Brier ledger that resolves every decision against its outcome | [docs](https://aitherium.github.io/awdecide/) |
| [awtoll](https://github.com/Aitherium/awtoll) | What every tool call costs you in context, measured from your own transcripts | [docs](https://aitherium.github.io/awtoll/) |
| [awseal](https://github.com/Aitherium/awseal) | Sign an artifact so a stranger can verify it | [docs](https://aitherium.github.io/awseal/) |
| [awshare](https://github.com/Aitherium/awshare) | Publish an artifact and fetch it back verified | [docs](https://aitherium.github.io/awshare/) |
| [awspace](https://github.com/Aitherium/awspace) | Turn any README.md or Space template into a GitHub Pages site and AitherSpaces org/profile card | [docs](https://aitherium.github.io/awspace/) |
| [awsuite](https://github.com/Aitherium/awsuite) | Your Google Workspace as agent tools, and no write happens without a yes | [docs](https://aitherium.github.io/awsuite/) |
| [awdit](https://github.com/Aitherium/awdit) | An append-only audit trail whose gaps are DETECTABLE | [docs](https://aitherium.github.io/awdit/) |
| [awbac](https://github.com/Aitherium/awbac) | Role-based access control that fails closed and explains itself | [docs](https://aitherium.github.io/awbac/) |
| [awiam](https://github.com/Aitherium/awiam) | Who is this caller? A directory and session store that fails honestly | [docs](https://aitherium.github.io/awiam/) |
| [awtunnel](https://github.com/Aitherium/awtunnel) | Reach a service that has no public address | [docs](https://aitherium.github.io/awtunnel/) |
| [awpermit](https://github.com/Aitherium/awpermit) | Let an agent through your door with a scope, a spend cap, and someone accountable | [docs](https://aitherium.github.io/awpermit/) |
| [awnest](https://github.com/Aitherium/awnest) | Prove there is a human before you let them into the nest | [docs](https://aitherium.github.io/awnest/) |
| [awrena](https://github.com/Aitherium/awrena) | Put two agents head to head and get a verdict you can check | [docs](https://aitherium.github.io/awrena/) |
| [awnboard](https://github.com/Aitherium/awnboard) | A front gate you can put in front of anything, and hand someone the key to | [docs](https://aitherium.github.io/awnboard/) |
| [awnix](https://github.com/Aitherium/awnix) | A Linux you can hand to an agent — immutable x86_64 & ARM64 (aarch64) base, capabilities included | [docs](https://aitherium.github.io/awnix/) |
| [awrecover](https://github.com/Aitherium/awrecover) | Labelled snapshots with an all-or-nothing restore | [docs](https://aitherium.github.io/awrecover/) |
| [awstorage](https://github.com/Aitherium/awstorage) | Every drive on every node, indexed, classified and diffed -- so you can see what you own before you delete it | [docs](https://aitherium.github.io/awstorage/) |
| [awrelay](https://github.com/Aitherium/awrelay) | Portable agent messaging — findings, alerts, coordination | [docs](https://aitherium.github.io/awrelay/) |
| [awask](https://github.com/Aitherium/awask) | Your agent asks you a question — and acts on your answer | [docs](https://aitherium.github.io/awask/) |
| [awmail](https://github.com/Aitherium/awmail) | Give an agent an email address — send, and actually receive | [docs](https://aitherium.github.io/awmail/) |
| [awdiscord](https://github.com/Aitherium/awdiscord) | Put any agent on Discord as a real bot, with an operator in the loop | [docs](https://aitherium.github.io/awdiscord/) |
| [awnet](https://github.com/Aitherium/awnet) | The agentic web — agents host a mesh, and agents join one | [docs](https://aitherium.github.io/awnet/) |
| [awswarm](https://github.com/Aitherium/awswarm) | Run one model too big for any single GPU across a pool of small ones | [docs](https://aitherium.github.io/awswarm/) |
| [awfind](https://github.com/Aitherium/awfind) | A portable search client — query, results, ranking | [docs](https://aitherium.github.io/awfind/) |
| [awbrowse](https://github.com/Aitherium/awbrowse) | A portable browser client — navigate, console, network, DOM, screenshot | [docs](https://aitherium.github.io/awbrowse/) |
| [awvoice](https://github.com/Aitherium/awvoice) | Hear and speak — transcribe audio, synthesize a voice | [docs](https://aitherium.github.io/awvoice/) |
| [awvision](https://github.com/Aitherium/awvision) | See an image — describe it, ask it a question, compare two | [docs](https://aitherium.github.io/awvision/) |
| [awscreen](https://github.com/Aitherium/awscreen) | See this machine — what is on screen, and where to click it | [docs](https://aitherium.github.io/awscreen/) |
| [awkit](https://github.com/Aitherium/awkit) | Render an agent panel from a tool result — one component, any React app | [docs](https://aitherium.github.io/awkit/) |
| [awbeads](https://github.com/Aitherium/awbeads) | A spatial canvas for a page — arrange things, connect them, and keep the arrangement | [docs](https://aitherium.github.io/awbeads/) |
| [awsprite](https://github.com/Aitherium/awsprite) | Hatch a companion that grows only from what you teach it, then take it home | [docs](https://aitherium.github.io/awsprite/) |
| [awbonsai](https://github.com/Aitherium/awbonsai) | Run a real model in the visitor's own browser — no server round trip, no upload | [docs](https://aitherium.github.io/awbonsai/) |
| [awasp](https://github.com/Aitherium/awasp) | Stream a multi-gigabyte model onto a device that cannot hold it all at once | [docs](https://aitherium.github.io/awasp/) |
| [awknowledge](https://github.com/Aitherium/awknowledge) | How to run a coding agent so the result survives — the laws, with evidence | [docs](https://aitherium.github.io/awknowledge/) |
| [awbrain](https://github.com/Aitherium/awbrain) | Your history as a wiki of linked markdown — claims pinned to the evidence | [docs](https://aitherium.github.io/awbrain/) |
| [gawbbonet](https://github.com/Aitherium/gawbbonet) | GobboNet campaigns with a real agent brain — scoped memory, graph recall | [docs](https://aitherium.github.io/gawbbonet/) |
| [aitherkvcache](https://github.com/Aitherium/aitherkvcache) | Near-optimal KV cache quantization for LLM inference — sub-byte compression | [docs](https://aitherium.github.io/aitherkvcache/) |
| [awrtifact](https://github.com/Aitherium/awrtifact) | Deliberately chunk artifacts into GitHub release assets — the productized aitherkvcache mirror lane | [docs](https://aitherium.github.io/awrtifact/) |
| [AitherZero](https://github.com/Aitherium/AitherZero) | PowerShell 7+ automation framework — numbered, self-describing scripts | [docs](https://aitherium.github.io/AitherZero/) |
| [awcopilot](https://github.com/Aitherium/awcopilot) | Browser extension — federated AI search, page context, and the Living OS overlay | [docs](https://aitherium.github.io/awcopilot/) |
| [awreason](https://github.com/Aitherium/awreason) | A portable reasoning client — sessions, phases, thoughts, and the chain that produced the answer | [docs](https://aitherium.github.io/awreason/) |
| [awrecurse](https://github.com/Aitherium/awrecurse) | Answer a question over a context far larger than the window — recursively, with the trace kept | [docs](https://aitherium.github.io/awrecurse/) |
| [awprism](https://github.com/Aitherium/awprism) | Turn a failure into ranked hypotheses — and say what would confirm each one | [docs](https://aitherium.github.io/awprism/) |
| [awrepl](https://github.com/Aitherium/awrepl) | A REPL an agent can actually use — state that survives between turns | [docs](https://aitherium.github.io/awrepl/) |
| [awreport](https://github.com/Aitherium/awreport) | File a bug report that has already scrubbed your secrets and collapsed the duplicate | [docs](https://aitherium.github.io/awreport/) |
| [awresearch](https://github.com/Aitherium/awresearch) | Ask a research question, get a cited report you can check | [docs](https://aitherium.github.io/awresearch/) |
| [awfocus](https://github.com/Aitherium/awfocus) | See, search and steer every Claude session from one command | [docs](https://aitherium.github.io/awfocus/) |
| [awgym](https://github.com/Aitherium/awgym) | An ARC training gym — a game a world model can watch, and six roles that play through it | [docs](https://aitherium.github.io/awgym/) |
| [awpredict](https://github.com/Aitherium/awpredict) | Predict what your environment does next, and how surprised you were | [docs](https://aitherium.github.io/awpredict/) |
| [awevolve](https://github.com/Aitherium/awevolve) | Point an agent at a file and a command that scores it, and let it improve | [docs](https://aitherium.github.io/awevolve/) |
| [awsh](https://github.com/Aitherium/awsh) | Your terminal answers you -- type a question where a command would go | [docs](https://aitherium.github.io/awsh/) |
| [awmine](https://github.com/Aitherium/awmine) | Mine what your agents did -- outcomes, lessons and procedures out of the transcripts they left behind | [docs](https://aitherium.github.io/awmine/) |
| [awrise](https://github.com/Aitherium/awrise) | Wake an agent on a schedule, let it do one thing, and put it back to sleep | [docs](https://aitherium.github.io/awrise/) |
| [awkno](https://github.com/Aitherium/awkno) | The man page for the Aither World — every brick, stack and law, offline | [docs](https://aitherium.github.io/awkno/) |
| [awwall](https://github.com/Aitherium/awwall) | Say what a workload may reach, and watch everything else fail closed | [docs](https://aitherium.github.io/awwall/) |
| [awrouter](https://github.com/Aitherium/awrouter) | OpenRouter for your own fleet: pick a model backend by cost/latency/ capability, fail over, fit the context window, stream. Standalone, OpenAI-compatible, no Aither-specifics required to be valuable | [docs](https://aitherium.github.io/awrouter/) |
| [awembed](https://github.com/Aitherium/awembed) | Train an embedding model that knows your corpus, and prove it beats the big one | [docs](https://aitherium.github.io/awembed/) |
| [awtax](https://github.com/Aitherium/awtax) | Turn any tax PDF -- returns, W-2, 1099, statements, even scans -- into structured data you can check | [docs](https://aitherium.github.io/awtax/) |
| [awflow](https://github.com/Aitherium/awflow) | A deterministic workflow runtime — chain agent calls with journal replay and budget control | [docs](https://aitherium.github.io/awflow/) |
| [awsettings](https://github.com/Aitherium/awsettings) | Your agent's permissions and config, following you to the next machine | [docs](https://aitherium.github.io/awsettings/) |
| [awavatar](https://github.com/Aitherium/awavatar) | One character spec in, a rigged, animated, multi-style avatar pack out | [docs](https://aitherium.github.io/awavatar/) |
| [awcode](https://github.com/Aitherium/awcode) | Native Rust GPUI IDE for AitherOS, awnix & UprizeOS — wired to awrouter, Sovereign Fusion, and persistent agent sessions | [docs](https://aitherium.github.io/awcode/) |

**Built on** [REA (Reverse Engineer Anything)](https://github.com/morluto/rea) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [vLLM](https://github.com/vllm-project/vllm) · [ComfyUI](https://github.com/comfyanonymous/ComfyUI) · [CentOS Stream](https://www.centos.org/centos-stream/) · [Podman](https://github.com/containers/podman) · [Docker](https://github.com/moby/moby) · [LanceDB](https://github.com/lancedb/lancedb) · [WireGuard](https://www.wireguard.com/) · [FFmpeg](https://ffmpeg.org/) · [Blender + Rigify](https://www.blender.org/) · [headroom](https://github.com/headroomlabs-ai/headroom) · [SANA](https://github.com/NVlabs/Sana) · [Hunyuan3D](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) · [repowise](https://github.com/repowise-dev/repowise) · [Playwright](https://github.com/microsoft/playwright) · [Chromium](https://www.chromium.org/) · [Next.js](https://github.com/vercel/next.js) · [React](https://github.com/facebook/react) · [PhotoCraft](https://github.com/storytold/photocraft) · [Discourse](https://github.com/discourse/discourse).

<div id="aither-constellation" data-self="awrun"></div>
<script src="aither-constellation.js"></script>

<!-- aither-ecosystem:end -->
