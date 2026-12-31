# AZAAB Mesh Execution Specification (`v0.4` Planner + `v2.0` Network Protocol)

**Author:** Sheikh Muhammad Amir Arsalan Ullah Chishti

This document describes how AZAAB turns heterogeneous everyday devices (phones, laptops, Raspberry Pis, routers, and future relay nodes) into a cooperative, sandboxed compute mesh without trusting any peer with arbitrary code execution.

## 1. Core Security Model

Every work unit sent across the mesh is a **compiled `.azbc` (`AZBC1`) layer capsule** paired with an **`.azm` (`AZM1`) weight shard**:

1. **Zero Ambient Access:** A compute shard declares zero filesystem or socket capabilities (`(none, pure compute sandbox)`). The receiving node's VM refuses any unexpected `CapCall`.
2. **Hard Memory Ceiling:** Each node advertises its free RAM budget (`node_ram_bytes`) and Flash cache budget (`node_flash_bytes`). The mesh planner never assigns a layer whose `peak_data_bytes` exceeds `node_ram_bytes`.
3. **Deterministic Op Fuel:** Each shard carries an `ops_budget`. The receiver VM enforces fuel metering so a malformed shard cannot hang a peer device.
4. **Integrity Verification:** Both `.azbc` and `.azm` payloads are checked via FNV-1a 64-bit checksums before execution (v2.0 adds Ed25519 publisher signatures and optional encrypted transport).

## 2. Automatic Layer Partitioning Algorithm (`src/mesh.rs`)

Given:
- A model with `L` sequential layers, each with `(name, flash_bytes, activation_ram_bytes, ops_cost)`
- A cluster manifest of `K` devices, each with `(id, tier, ram_bytes, flash_bytes, latency_ms, bandwidth_mbps)`

The planner (`azaab mesh plan <model_spec.json|demo>`) automatically:
1. Filters out nodes that cannot hold the minimum activation buffer or single layer chunk.
2. Scores each eligible node by `tier` (preferring LAN/local devices over WAN relays to preserve privacy and latency), available RAM headroom, and Flash capacity.
3. Packs contiguous layer spans greedily onto each node (minimizing inter-device activation hops, matching pipeline parallelism).
4. If a single device can hold the full model locally, keeps 100% of layers on-device (zero network hop).
5. If no single device fits (for example, a 4-phone community cluster pooling RAM for a larger model), produces a deterministic pipeline plan mapping `layer_range -> node_id`, exact RAM/Flash utilization per node, estimated transfer bytes per token, and privacy classification (`local-only` vs `lan-mesh` vs `wan-relay`).

## 3. Two Deployment Tiers

### Tier A: Local LAN / Wi-Fi Community Cluster (Priority)
- Discovery: mDNS / local broadcast on home, school, or lab Wi-Fi.
- Privacy: Activations stay on local hardware; no cloud ISP dependency.
- Transport: Length-prefixed binary frames carrying `(shard_id, activation_dtype, len, fnv1a_checksum, payload)`.

### Tier B: Internet Relay Mesh (v2.0 Extension)
- For public open-weight models when local nodes lack capacity.
- Uses capability-less `.azbc` capsules with strict op fuel, reproducible output spot-checks (redundant verification of random layer outputs), and optional split/masked activations for privacy-sensitive prompts.
