//! The per-bind texture check of native draw lists
//! (`HAYT_METAL_NATIVE_DRAWS=1`), and the counters that say why a table
//! slot cannot be mapped to a mirror entry.
//!
//! A bind that reads textures or samplers through tables is served natively
//! when every slot the shader's used-resource list names is in a heap the
//! list bound, that heap has a mirror, and the slot's mirror entry names a
//! bridge texture (or, for a sampler, a native sampler). The first slot that
//! fails stops the bind ([`TextureBlock`]). "A slot outside the bound heaps"
//! was one block for what are several causes (a root parameter the title did
//! not set, a table in another heap, a slot past its heap's end, ...), so
//! each failing slot is counted by [`Cause`], with the first one of each bind
//! counted per bind, and by whether the shader also indexes the heap itself
//! (bindless). The census prints them in [`report`].










#[cfg(test)]
mod tests {
    use super::*;

    fn texture(slot: u8, offset: u32) -> UsedResource {
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: offset,
            lower_bound: 0,
            stride: 8,
            dwords: 8,
            user_data: 0,
            slot,
        }
    }

    fn check(state: &State, used: &[UsedResource], made: &[(u8, u32)]) -> Result<(), TextureBlock> {
        state.native_texture_slots(false, used, made, false, &mut Vec::new())
    }

    fn binds(cause: Cause) -> u64 {
        BINDS[cause as usize].iter().map(|c| c.load(Relaxed)).sum()
    }

    fn slots(cause: Cause) -> u64 {
        SLOTS[cause as usize].iter().map(|c| c.load(Relaxed)).sum()
    }

    /// The immediate samplers of a program (the root signature fixes them)
    /// are no heap slots: the check passes them, whatever the list bound.
    /// They were most of the census's "a slot outside the bound heaps".
    #[test]
    fn an_immediate_sampler_is_no_table_slot() {
        let sampler = UsedResource {
            kind: ResourceType::Sampler,
            root: RootType::ImmediateSampler,
            dwords: 4,
            ..texture(0, 0)
        };
        let before = IMMEDIATE.load(Relaxed);
        let state = State::default();
        assert_eq!(check(&state, &[sampler, sampler], &[]), Ok(()));
        assert!(IMMEDIATE.load(Relaxed) >= before + 2);
        // A texture table next to it still has to be mapped.
        assert_eq!(
            check(&state, &[sampler, texture(0, 0)], &[]),
            Err(TextureBlock::Unmapped)
        );
        // A sampler of a heap table is still checked.
        let heap_sampler = UsedResource {
            root: RootType::Table,
            ..sampler
        };
        assert_eq!(
            check(&state, &[heap_sampler], &[]),
            Err(TextureBlock::Unmapped)
        );
    }

    #[test]
    fn the_old_classes_are_kept() {
        assert_eq!(CAUSE_NAMES.len(), CAUSES);
        assert_eq!(Cause::NoTexture as usize, CAUSES - 1);
        for cause in [
            Cause::RootUnset,
            Cause::RootOther,
            Cause::FreshSampler,
            Cause::NoneBound,
            Cause::OtherHeap,
            Cause::NoHeap,
            Cause::PastEnd,
            Cause::NoHost,
        ] {
            assert_eq!(cause.block(), TextureBlock::Unmapped, "{cause:?}");
        }
        assert_eq!(Cause::NoMirror.block(), TextureBlock::NoMirror);
        assert_eq!(Cause::NoSampler.block(), TextureBlock::NoSampler);
        assert_eq!(Cause::NoTexture.block(), TextureBlock::NoTexture);
    }

    /// A slot whose root parameter was never set, or holds something else,
    /// or whose list bound no heap, is told apart.
    #[test]
    fn a_slot_with_no_table_says_why() {
        let (unset, other, none) = (
            binds(Cause::RootUnset),
            binds(Cause::RootOther),
            binds(Cause::NoneBound),
        );
        let mut state = State::default();
        assert_eq!(
            check(&state, &[texture(0, 0)], &[]),
            Err(TextureBlock::Unmapped)
        );
        assert!(binds(Cause::RootUnset) > unset);
        state.graphics = vec![
            Root::Constants(vec![1, 2]),
            Root::View(0x1000),
            Root::Table(0x4000),
        ];
        assert_eq!(
            check(&state, &[texture(0, 0)], &[]),
            Err(TextureBlock::Unmapped)
        );
        assert_eq!(
            check(&state, &[texture(1, 0)], &[]),
            Err(TextureBlock::Unmapped)
        );
        assert!(binds(Cause::RootOther) >= other + 2);
        // A table, but the list bound no heap.
        assert_eq!(
            check(&state, &[texture(2, 0)], &[]),
            Err(TextureBlock::Unmapped)
        );
        assert!(binds(Cause::NoneBound) > none);
        // Nothing the shader reads through tables: nothing stops it.
        assert_eq!(check(&state, &[], &[]), Ok(()));
    }

    /// The first failing slot counts for its bind, later ones for their
    /// slots only.
    #[test]
    fn the_first_failing_slot_is_the_binds() {
        let (unset, slots_unset, slots_other) = (
            binds(Cause::RootUnset),
            slots(Cause::RootUnset),
            slots(Cause::RootOther),
        );
        // `State` has a `Drop`: no struct update.
        #[allow(clippy::field_reassign_with_default)]
        let state = {
            let mut state = State::default();
            state.graphics = vec![Root::None, Root::Constants(Vec::new())];
            state
        };
        let sampler = UsedResource {
            kind: ResourceType::Sampler,
            dwords: 4,
            ..texture(1, 0)
        };
        let used = [texture(0, 0), texture(0, 8), sampler];
        assert_eq!(check(&state, &used, &[]), Err(TextureBlock::Unmapped));
        assert!(binds(Cause::RootUnset) > unset);
        assert!(slots(Cause::RootUnset) >= slots_unset + 2);
        assert!(slots(Cause::RootOther) > slots_other);
    }
}
