use std::collections::{BTreeSet, HashMap};

use naga::back::spv::{self, ZeroInitializeWorkgroupMemoryMode};
use naga::valid::{Capabilities, ValidationFlags, Validator};
use spirv::{MemorySemantics, Op, Scope};

#[test]
fn wgsl_atomics_emit_relaxed_vulkan_semantics_in_each_address_space() {
    let module = naga::front::wgsl::parse_str(
        r#"
        @group(0) @binding(0) var<storage, read_write> storage_counter: atomic<u32>;
        var<workgroup> local_counter: atomic<u32>;

        @compute @workgroup_size(4)
        fn main() {
            atomicStore(&storage_counter, 1u);
            atomicStore(&local_counter, 2u);
            atomicAdd(&storage_counter, atomicLoad(&local_counter));
            atomicAdd(&local_counter, atomicLoad(&storage_counter));
            atomicCompareExchangeWeak(&storage_counter, 1u, 3u);
            atomicCompareExchangeWeak(&local_counter, 2u, 3u);
        }
        "#,
    )
    .expect("parse WGSL atomics");
    let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .expect("validate WGSL atomics");
    let options = spv::Options {
        zero_initialize_workgroup_memory: ZeroInitializeWorkgroupMemoryMode::None,
        ..Default::default()
    };
    let words = spv::write_vec(&module, &info, &options, None).expect("write SPIR-V");

    let mut constants = HashMap::new();
    let mut atomics = BTreeSet::new();
    let mut instructions = &words[5..]; // Skip the SPIR-V module header.
    while let Some(&header) = instructions.first() {
        let (instruction, rest) = instructions.split_at((header >> 16) as usize);
        instructions = rest;
        let opcode = Op::from_u32(header & 0xffff).expect("known SPIR-V opcode");
        let (scope_id, semantics_ids) = match opcode {
            Op::Constant => {
                constants.insert(instruction[2], instruction[3]);
                continue;
            }
            Op::AtomicStore => (instruction[2], &instruction[3..4]),
            Op::AtomicLoad | Op::AtomicIAdd => (instruction[4], &instruction[5..6]),
            Op::AtomicCompareExchange => (instruction[4], &instruction[5..7]),
            _ => continue,
        };
        let scope = Scope::from_u32(constants[&scope_id]).expect("known SPIR-V scope");
        for semantics_id in semantics_ids {
            // Relaxed atomics must have no storage-class bits (Vulkan VUID 10871).
            assert_eq!(
                constants[semantics_id],
                MemorySemantics::empty().bits(),
                "{opcode:?} with {scope:?} scope"
            );
        }
        atomics.insert((opcode, scope));
    }

    let expected = [
        Op::AtomicStore,
        Op::AtomicLoad,
        Op::AtomicIAdd,
        Op::AtomicCompareExchange,
    ]
    .into_iter()
    .flat_map(|opcode| [Scope::Device, Scope::Workgroup].map(|scope| (opcode, scope)))
    .collect();
    assert_eq!(atomics, expected);
}
