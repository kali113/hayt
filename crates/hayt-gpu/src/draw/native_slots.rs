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
    #[allow(unused_imports)]
    use hayt_shader::ResourceType;
    #[allow(unused_imports)]
    use hayt_shader::RootType;
    #[allow(unused_imports)]
    use hayt_shader::UsedResource;
    #[allow(unused_imports)]
    use std::sync::atomic::Ordering::Relaxed;
    #[allow(unused_imports)]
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







}
