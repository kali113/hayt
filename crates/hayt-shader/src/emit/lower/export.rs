//! Vertex, pixel, and mesh export emission.

use super::*;

impl<'a> Lower<'a> {
    pub(super) fn exported_out(&self, b: usize) -> bool {
        self.exported[b] || self.has_done_export(b)
    }

    pub(super) fn has_done_export(&self, b: usize) -> bool {
        (0..self.x.p.blocks[b].insts.len())
            .any(|i| self.exports.get(&(b, i)).is_some_and(|e| e.done))
    }

    pub(super) fn export(&mut self, b: usize, i: usize) -> Result<(), Why> {
        let e = *self
            .exports
            .get(&(b, i))
            .ok_or("an export I/O raising did not see")?;
        if e.compressed {
            return Err("a compressed export");
        }
        let guard = self.guard(b, i)?;
        let mesh = self.s.mesh.is_some();
        let c = self.cur;
        // A pixel export whose lanes outside its guard the `done` export
        // after it discards: what those lanes write is lost, so it stores in
        // every lane.
        if let Some(g) = guard
            && !mesh
            && !(self.s.pixel && !e.done && self.discarded_at_done(b, i))
        {
            if !(e.done && self.s.pixel) {
                return Err("a conditional export");
            }
            let t = self.s.m.bool(true);
            let kill = self.s.m.bin(c, Bin::Xor, g, t);
            self.s
                .op(c, "discard", Attr::NoUnwind, self.s.t.void, 82, &[kill]);
        }
        if mesh && e.target == Target::Primitive {
            return self.emit_indices(e, guard);
        }
        let param_row = |usage: Usage, row: u8| match usage {
            // The 2020 compiler leaves a mesh program's first entry zeroed
            // (usage "position"): its row is the one no other entry names.
            Usage::Other(0) if mesh => self.unnamed_row(),
            _ => Some(row),
        };
        // (output element, channel) per exported channel; per-primitive
        // outputs are elements of `prims`.
        let mut stores = Vec::new();
        let primitive = matches!(e.target, Target::PrimitiveParam { .. });
        let outputs = if primitive {
            &self.s.prims
        } else {
            &self.s.outputs
        };
        let by_kind = |kind: u8| outputs.iter().position(|o| o.kind == kind);
        // 16-bit vertex outputs: the halves each dword carries, as (output
        // element, channel, high half) per channel.
        let halves = match e.target {
            Target::Param { usage, row } => {
                param_row(usage, row).and_then(|r| self.half_outputs.get(&r).map(|&h| (r, h)))
            }
            _ => None,
        };
        if let Some((row, pack2)) = halves {
            for ch in 0..4u8 {
                let Some(value) = e.values[usize::from(ch)] else {
                    continue;
                };
                for high in [false, true] {
                    let h = 2 * ch + u8::from(high);
                    let src = if pack2 {
                        packed_half(&self.x.outputs, row, h)
                    } else {
                        (!high).then_some((row, ch))
                    };
                    let found = src.and_then(|(r, c)| {
                        outputs.iter().position(|o| {
                            o.row == Some(u32::from(r)) && c >= o.col && c < o.col + o.cols
                        })
                    });
                    if let Some(id) = found {
                        let col = src.expect("found").1 - outputs[id].col;
                        stores.push((id, col, value, Some(high)));
                    }
                }
            }
        }
        for ch in 0..4u8 {
            let Some(value) = e.values[usize::from(ch)] else {
                continue;
            };
            if halves.is_some() {
                break;
            }
            let found = match e.target {
                Target::Color(n) => outputs
                    .iter()
                    .position(|o| o.kind == 16 && o.row == Some(u32::from(n)))
                    .map(|id| (id, ch)),
                Target::Position(0) => by_kind(3).map(|id| (id, ch)),
                Target::Depth => match ch {
                    0 => by_kind(17)
                        .or(by_kind(18))
                        .or(by_kind(19))
                        .map(|id| (id, 0)),
                    1 => by_kind(20).map(|id| (id, 0)),
                    2 => by_kind(14).map(|id| (id, 0)),
                    _ => None,
                },
                Target::Param { usage, row } | Target::PrimitiveParam { usage, row } => {
                    let row = param_row(usage, row);
                    outputs
                        .iter()
                        .position(|o| {
                            row.is_some_and(|r| o.row == Some(u32::from(r)))
                                && ch >= o.col
                                && ch < o.col + o.cols
                        })
                        .map(|id| (id, ch - outputs[id].col))
                }
                Target::Null | Target::Unread => None,
                Target::Position(n @ 1..=2) => {
                    // shortcut: without the misc vector (point size, render
                    // target or viewport index) pos1 and pos2 carry the clip
                    // then cull distances, in semantic order.
                    if outputs.iter().any(|o| matches!(o.kind, 4 | 5)) {
                        return Err("render-target or viewport index exports");
                    }
                    // The console signature's distance channels in order,
                    // each found in what is declared now: softened clip
                    // distances are still the clip distances, and columns
                    // that never clip may be gone (`mesh::distance`,
                    // `mesh::trim_clip`).
                    let mut dists: Vec<&SigElement> =
                        self.x.outputs.iter().filter(|o| matches!(o.kind, 6 | 7) && o.row.is_some()).collect();
                    dists.sort_by_key(|o| (o.kind, o.index));
                    let flat: Vec<Option<(usize, u8)>> = dists
                        .iter()
                        .flat_map(|o| (0..o.cols).map(move |c| (o.row, o.col + c)))
                        .map(|(row, c)| {
                            outputs
                                .iter()
                                .position(|o| mesh::distance(o).is_some() && o.row == row && c >= o.col && c < o.col + o.cols)
                                .map(|id| (id, c - outputs[id].col))
                        })
                        .collect();
                    // Channels past the distances the signature declares are
                    // ones the clipper does not enable (`PA_CL_VS_OUT_CNTL`).
                    let k = usize::from(n - 1) * 4 + usize::from(ch);
                    flat.get(k).copied().flatten()
                }
                Target::Position(_) => return Err("clip, cull or point-size exports"),
                Target::Primitive => return Err("a primitive export"),
            };
            if let Some((id, col)) = found {
                stores.push((id, col, value, None));
            }
        }
        fn elements<'l>(l: &'l mut Lower, primitive: bool) -> &'l mut Vec<SigElement> {
            if primitive {
                &mut l.s.prims
            } else {
                &mut l.s.outputs
            }
        }
        if stores
            .iter()
            .any(|s| s.3.is_none() && elements(self, primitive)[s.0].half)
        {
            return Err("a 16-bit output the stage data does not mark");
        }
        // A mesh lane writes its own vertex or primitive, where it exports.
        let at = if mesh {
            self.begin_guarded(guard)
        } else {
            None
        };
        let (name, opcode) = match (mesh, primitive) {
            (false, _) => ("storeOutput", 5),
            (true, false) => ("storeVertexOutput", 171),
            (true, true) => ("storePrimitiveOutput", 172),
        };
        // Every value first, then the stores, an element's channels side by
        // side. Metal's DXIL converter (behind D3DMetal) makes one vector
        // write of an element's channel stores, where the first of them is:
        // a channel converted between two stores would be used there before
        // it exists, which the converter does not notice and the Apple GPU
        // compiler crashes on.
        // Compilers emit an element's stores together; hosts expect that.
        let pull = mesh && !primitive && self.x.mac.mesh_pull;
        let packed: Vec<bool> = if pull {
            let keep = self.x.mac.pull_keep.as_ref();
            mesh::pull_places(&self.s.outputs, keep)
                .0
                .iter()
                .map(|p| p.is_some_and(|p| p.packed))
                .collect()
        } else {
            Vec::new()
        };
        let mut ready = Vec::with_capacity(stores.len());
        for (id, col, value, half) in stores {
            let mut x = self.i32_of(value)?;
            let is_packed = packed.get(id).copied().unwrap_or(false);
            if is_packed {
                let Some(high) = half else {
                    return Err("mesh pull: packed half output written without 16-bit compression");
                };
                let c = self.cur;
                let k = if high {
                    self.s.m.i32(16)
                } else {
                    self.s.m.i32(0xFFFF)
                };
                x = self.s.m.bin(c, if high { Bin::LShr } else { Bin::And }, x, k);
            } else if let Some(high) = half {
                // An f16 half, declared a 32-bit float on the host.
                let c = self.cur;
                if high {
                    let k16 = self.s.m.i32(16);
                    x = self.s.m.bin(c, Bin::LShr, x, k16);
                }
                let f = self.f16_to_f32(c, x);
                x = self.as_int(f);
            }
            let el = &mut elements(self, primitive)[id];
            el.usage |= 1 << col;
            let (suffix, x) = match el.comp {
                _ if pull => (".i32", x),
                9 if half.is_some() => (".f32", self.as_float(x)),
                9 => {
                    let f = match self.floats.get(&value) {
                        Some(&f) => f,
                        None => self.as_float(x),
                    };
                    (".f32", f)
                }
                _ => (".i32", x),
            };
            ready.push((id, col, suffix, x));
        }
        let thread = (mesh && !ready.is_empty()).then(|| self.mesh_thread());
        // Stable: two stores of one channel keep their order.
        ready.sort_by_key(|&(id, col, ..)| (id, col));
        if self.s.pixel && e.target == Target::Color(0)
            && let Some(limit) = self.x.mac.reflection_limit.map(f32::from_bits)
            && (0.0001..=64.0).contains(&limit)
            && ready.len() >= 3
            && ready[..3].iter().enumerate().all(|(channel, entry)| {
                entry.0 == ready[0].0 && usize::from(entry.1) == channel && entry.2 == ".f32"
            })
        {
            let peak = self.binary(35, ready[0].3, ready[1].3);
            let peak = self.binary(35, peak, ready[2].3);
            let knee = self.s.m.f32((limit * 0.5).to_bits());
            let base = self.binary(35, peak, knee);
            let ratio = self.s.m.bin(c, Bin::SDiv, knee, base);
            let two = self.s.m.f32(2.0f32.to_bits());
            let taper = self.s.m.bin(c, Bin::Sub, two, ratio);
            let scale = self.s.m.bin(c, Bin::Mul, ratio, taper);
            for channel in &mut ready[..3] {
                channel.3 = self.s.m.bin(c, Bin::Mul, channel.3, scale);
            }
        }
        if pull {
            let mut vertex = Vec::with_capacity(ready.len());
            for (id, col, _, x) in ready {
                vertex.push((id, col, x));
            }
            self.pull_vertex(&vertex)?;
            self.end_guarded(at, &[]);
            return Ok(());
        }
        for (id, col, suffix, x) in ready {
            let mut args = vec![
                self.s.m.i32(id as u32),
                self.s.m.i32(0),
                self.s.m.i8(col),
                x,
            ];
            args.extend(thread);
            let void = self.s.t.void;
            self.s.op(
                self.cur,
                &format!("{name}{suffix}"),
                Attr::NoUnwind,
                void,
                opcode,
                &args,
            );
        }
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// Mesh: `exp prim` as the lane's primitive. Each corner takes ten
    /// bits: a 9-bit vertex index and, above it, its edge flag (bits 9, 19
    /// and 29), which only the console's edge-flag rasterisation reads and
    /// which is no part of the index. Bit 31 culls it (all indices 0: no
    /// area).
    pub(super) fn emit_indices(&mut self, e: &Export, guard: Option<V>) -> Result<(), Why> {
        let v = e.values[0].ok_or("a primitive export without its indices")?;
        let x = self.i32_of(v)?;
        if self.pull_once.is_some() {
            self.pull_once_export(x, guard);
            return Ok(());
        }
        let at = self.begin_guarded(guard);
        let c = self.cur;
        let z = self.s.m.i32(0);
        let culled = self.s.m.cmp(c, pred::SLT, x, z);
        let mut raw_idx = Vec::with_capacity(3);
        for k in 0..3 {
            let (shift, mask) = (self.s.m.i32(10 * k), self.s.m.i32(0x1FF));
            let i = self.s.m.bin(c, Bin::LShr, x, shift);
            let i = self.s.m.bin(c, Bin::And, i, mask);
            raw_idx.push(self.s.m.select(c, culled, z, i));
        }
        if self.x.mac.mesh_pull {
            let (_, _, _, first) = self.pull_base();
            let c = self.cur;
            let mut indices = [first; 3];
            for (k, slot) in indices.iter_mut().enumerate() {
                *slot = self.s.m.bin(c, Bin::Add, first, raw_idx[k]);
            }
            self.pull_indices(indices);
            self.end_guarded(at, &[]);
            return Ok(());
        }
        let mut args = vec![self.mesh_thread()];
        args.extend(raw_idx);
        let void = self.s.t.void;
        self.s
            .op(c, "emitIndices", Attr::NoUnwind, void, 169, &args);
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// The per-vertex arbitrary row no mesh output entry names but one
    /// (the 2020 compiler's zeroed entry).
    pub(super) fn unnamed_row(&self) -> Option<u8> {
        let StageIo::Ms(ms) = &self.x.native.io else {
            return None;
        };
        let named = |r: u32| {
            ms.outputs
                .iter()
                .any(|o| o.param & 0x80 == 0 && o.usage != Usage::Other(0) && u32::from(o.row) == r)
        };
        let free: std::collections::BTreeSet<u32> = self
            .x
            .outputs
            .iter()
            .filter(|o| o.kind == 0)
            .filter_map(|o| o.row)
            .filter(|&r| !named(r))
            .collect();
        match free.into_iter().collect::<Vec<_>>()[..] {
            [r] => u8::try_from(r).ok(),
            _ => None,
        }
    }
}
