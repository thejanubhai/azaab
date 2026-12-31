//! Automatic Mesh Layer Partitioner (`azaab mesh plan`).
//!
//! Splits a multi-layer `.azm` model across heterogeneous devices (phones, laptops,
//! Raspberry Pis, CCTV MCUs, or optional WAN relay nodes) strictly honoring each
//! node's declared RAM, Flash, and op budgets while keeping activations local first.

use std::fmt;

use crate::azm::fnv1a_64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NetworkTier {
    Local,
    Lan,
    WanRelay,
}

impl fmt::Display for NetworkTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Local => f.write_str("local"),
            Self::Lan => f.write_str("lan"),
            Self::WanRelay => f.write_str("wan-relay"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct MeshNode {
    pub id: String,
    pub tier: NetworkTier,
    pub ram_bytes: u64,
    pub flash_bytes: u64,
    pub ops_cap: u64,
    pub rtt_ms: u32,
}

#[derive(Debug, Clone)]
pub struct ModelLayer {
    pub name: String,
    pub flash_bytes: u64,
    pub ram_bytes: u64,
    pub ops_cost: u64,
    pub out_activation_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct ShardAssignment {
    pub node_id: String,
    pub tier: NetworkTier,
    pub layers: Vec<String>,
    pub flash_used: u64,
    pub ram_peak: u64,
    pub ops_used: u64,
    pub outgoing_bytes: u64,
    pub capsule_checksum: u64,
}

#[derive(Debug, Clone)]
pub struct MeshPlan {
    pub privacy_scope: &'static str,
    pub shards: Vec<ShardAssignment>,
    pub total_hops: usize,
    pub total_transfer_bytes: u64,
}

impl MeshPlan {
    pub fn pretty_print(&self) -> String {
        let mut out = String::new();
        out.push_str("AZAAB Mesh Execution Plan (auto-selected, zero ambient capabilities)\n");
        out.push_str(&format!("  privacy_scope       : {}\n", self.privacy_scope));
        out.push_str(&format!("  pipeline_shards     : {}\n", self.shards.len()));
        out.push_str(&format!("  inter_device_hops   : {}\n", self.total_hops));
        out.push_str(&format!(
            "  activation_transfer : {} B / token\n",
            self.total_transfer_bytes
        ));
        out.push_str("\n[shard_assignments]\n");
        for (idx, s) in self.shards.iter().enumerate() {
            out.push_str(&format!(
                "  shard#{} -> {} ({}) | layers=[{}] | ram={} B | flash={} B | ops={} | out={} B | checksum=0x{:016x}\n",
                idx,
                s.node_id,
                s.tier,
                s.layers.join(", "),
                s.ram_peak,
                s.flash_used,
                s.ops_used,
                s.outgoing_bytes,
                s.capsule_checksum
            ));
        }
        out
    }
}

/// Automatically choose the best execution plan:
/// 1. If a single local/LAN node fits the entire model, keep 100% on-device (0 hops).
/// 2. Otherwise greedily pack contiguous layers onto ordered nodes (Local -> LAN -> WAN),
///    respecting RAM, Flash, and ops budgets per node and minimizing activation hops.
pub fn plan_mesh(layers: &[ModelLayer], nodes: &[MeshNode]) -> Result<MeshPlan, String> {
    if layers.is_empty() {
        return Err("mesh error: model has no layers to partition".to_string());
    }
    if nodes.is_empty() {
        return Err("mesh error: no eligible compute nodes available".to_string());
    }

    let total_flash: u64 = layers.iter().map(|l| l.flash_bytes).sum();
    let max_ram: u64 = layers.iter().map(|l| l.ram_bytes).max().unwrap_or(0);
    let total_ops: u64 = layers.iter().map(|l| l.ops_cost).sum();

    let mut sorted_nodes = nodes.to_vec();
    // Prefer Local -> Lan -> WanRelay, then lower RTT, then larger RAM capacity.
    sorted_nodes.sort_by_key(|n| (n.tier, n.rtt_ms, std::cmp::Reverse(n.ram_bytes)));

    // Fast path: keep entire model on one Local/LAN node when possible (zero WAN exposure, zero hops).
    if let Some(best) = sorted_nodes.iter().find(|n| {
        n.tier != NetworkTier::WanRelay
            && n.flash_bytes >= total_flash
            && n.ram_bytes >= max_ram
            && n.ops_cap >= total_ops
    }) {
        let names: Vec<String> = layers.iter().map(|l| l.name.clone()).collect();
        let checksum = fnv1a_64(format!("{}:{}", best.id, names.join(",")).as_bytes());
        let privacy_scope = match best.tier {
            NetworkTier::Local => "local-only",
            NetworkTier::Lan => "lan-single-node",
            NetworkTier::WanRelay => "wan-single-node",
        };
        return Ok(MeshPlan {
            privacy_scope,
            shards: vec![ShardAssignment {
                node_id: best.id.clone(),
                tier: best.tier,
                layers: names,
                flash_used: total_flash,
                ram_peak: max_ram,
                ops_used: total_ops,
                outgoing_bytes: 0,
                capsule_checksum: checksum,
            }],
            total_hops: 0,
            total_transfer_bytes: 0,
        });
    }

    // Multi-node pipeline packing (contiguous spans to minimize hops).
    let mut shards: Vec<ShardAssignment> = Vec::new();
    let mut layer_idx = 0usize;
    let mut used_lan = false;
    let mut used_wan = false;

    for node in &sorted_nodes {
        if layer_idx >= layers.len() {
            break;
        }
        let mut assigned = Vec::new();
        let mut flash_used = 0u64;
        let mut ram_peak = 0u64;
        let mut ops_used = 0u64;
        let mut last_out = 0u64;

        while layer_idx < layers.len() {
            let l = &layers[layer_idx];
            let next_flash = flash_used.saturating_add(l.flash_bytes);
            let next_ram = ram_peak.max(l.ram_bytes);
            let next_ops = ops_used.saturating_add(l.ops_cost);

            if next_flash <= node.flash_bytes
                && next_ram <= node.ram_bytes
                && next_ops <= node.ops_cap
            {
                assigned.push(l.name.clone());
                flash_used = next_flash;
                ram_peak = next_ram;
                ops_used = next_ops;
                last_out = l.out_activation_bytes;
                layer_idx += 1;
            } else {
                break;
            }
        }

        if !assigned.is_empty() {
            match node.tier {
                NetworkTier::Lan => used_lan = true,
                NetworkTier::WanRelay => used_wan = true,
                NetworkTier::Local => {}
            }
            let checksum = fnv1a_64(format!("{}:{}", node.id, assigned.join(",")).as_bytes());
            let outgoing_bytes = if layer_idx < layers.len() {
                last_out
            } else {
                0
            };
            shards.push(ShardAssignment {
                node_id: node.id.clone(),
                tier: node.tier,
                layers: assigned,
                flash_used,
                ram_peak,
                ops_used,
                outgoing_bytes,
                capsule_checksum: checksum,
            });
        }
    }

    if layer_idx < layers.len() {
        return Err(format!(
            "mesh error: cluster capacity exhausted with {} of {} layers unassigned (next layer `{}` needs {} B ram, {} B flash, {} ops)",
            layers.len() - layer_idx,
            layers.len(),
            layers[layer_idx].name,
            layers[layer_idx].ram_bytes,
            layers[layer_idx].flash_bytes,
            layers[layer_idx].ops_cost
        ));
    }

    let total_hops = shards.len().saturating_sub(1);
    let total_transfer_bytes: u64 = shards.iter().map(|s| s.outgoing_bytes).sum();
    let privacy_scope = if used_wan {
        "hybrid-lan-wan-relay"
    } else if used_lan {
        "lan-community-mesh"
    } else {
        "local-only"
    };

    Ok(MeshPlan {
        privacy_scope,
        shards,
        total_hops,
        total_transfer_bytes,
    })
}

/// Built-in realistic demo cluster: local MCU + 3 LAN devices + 1 optional WAN relay.
/// The planner keeps layers local/LAN first and uses the WAN relay only when local capacity overflows.
pub fn demo_cluster_and_model(include_wan_overflow: bool) -> (Vec<ModelLayer>, Vec<MeshNode>) {
    let layer_count = if include_wan_overflow { 10 } else { 6 };
    let layers = (0..layer_count)
        .map(|i| ModelLayer {
            name: format!("bitnet_block_{}", i),
            flash_bytes: 96 * 1024, // 96 KiB packed t2 weights per block
            ram_bytes: 32 * 1024,   // 32 KiB activation scratchpad
            ops_cost: 2_000_000,
            out_activation_bytes: 2 * 1024, // 2 KiB compressed activation vector
        })
        .collect();

    let mut nodes = vec![
        MeshNode {
            id: "esp32_cam_01".to_string(),
            tier: NetworkTier::Local,
            ram_bytes: 64 * 1024,
            flash_bytes: 128 * 1024,
            ops_cap: 3_000_000,
            rtt_ms: 0,
        },
        MeshNode {
            id: "phone_android_a".to_string(),
            tier: NetworkTier::Lan,
            ram_bytes: 128 * 1024,
            flash_bytes: 256 * 1024,
            ops_cap: 6_000_000,
            rtt_ms: 6,
        },
        MeshNode {
            id: "phone_android_b".to_string(),
            tier: NetworkTier::Lan,
            ram_bytes: 128 * 1024,
            flash_bytes: 256 * 1024,
            ops_cap: 6_000_000,
            rtt_ms: 8,
        },
        MeshNode {
            id: "pi_zero_node".to_string(),
            tier: NetworkTier::Lan,
            ram_bytes: 96 * 1024,
            flash_bytes: 192 * 1024,
            ops_cap: 4_000_000,
            rtt_ms: 11,
        },
    ];
    if include_wan_overflow {
        nodes.push(MeshNode {
            id: "relay_edge_01".to_string(),
            tier: NetworkTier::WanRelay,
            ram_bytes: 512 * 1024,
            flash_bytes: 2 * 1024 * 1024,
            ops_cap: 20_000_000,
            rtt_ms: 48,
        });
    }

    (layers, nodes)
}
