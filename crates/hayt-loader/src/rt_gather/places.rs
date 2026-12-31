//! Where the title's functions and numbers lie that the walk goes through, and the bytes that show that they are there.
//! Offsets from the image's start; [`Places`] holds them as addresses.

use hayt_rt_gather::mem::Memory;
use hayt_rt_gather::world::World;

/// A call: where, and its five bytes.
type Call = (usize, [u8; 5]);

/// The title's one call of its walk.
pub(super) const WALK_CALL: Call = (0x16e_fab6, [0xe8, 0x15, 0x25, 0xb7, 0x01]);

/// The calls inside the title's walk (and of the functions it was split into) that ours makes in its place, each with
/// the function it leads to.
pub(super) const CALLS: [(Call, usize); 19] = [
    ((0x326_af31, [0xe8, 0xca, 0x6a, 0x02, 0xfd]), GEOMETRY),
    ((0x326_b1bc, [0xe8, 0x0f, 0x8a, 0xc2, 0x01]), INSTANCE),
    ((0x326_447f, [0xe8, 0x4c, 0xf7, 0xc2, 0x01]), INSTANCE),
    ((0x326_5669, [0xe8, 0x62, 0xe5, 0xc2, 0x01]), INSTANCE),
    ((0x326_578c, [0xe8, 0x3f, 0xe4, 0xc2, 0x01]), INSTANCE),
    ((0x326_5910, [0xe8, 0xbb, 0xe2, 0xc2, 0x01]), INSTANCE),
    ((0x326_5fbf, [0xe8, 0x0c, 0xdc, 0xc2, 0x01]), INSTANCE),
    ((0x326_28e2, [0xe8, 0x29, 0x44, 0x00, 0x00]), GIVEN[0]),
    ((0x326_293f, [0xe8, 0x9c, 0xcd, 0xef, 0x01]), GIVEN[2]),
    ((0x326_2985, [0xe8, 0xe6, 0x5e, 0x44, 0xfd]), GIVEN[1]),
    ((0x326_2997, [0xe8, 0xe4, 0x5a, 0x00, 0x00]), GIVEN[3]),
    ((0x326_2b2c, [0xe8, 0xff, 0x61, 0x00, 0x00]), GIVEN[5]),
    ((0x326_2b54, [0xe8, 0x87, 0x69, 0x00, 0x00]), GIVEN[6]),
    ((0x326_5d75, [0xe8, 0x76, 0x78, 0x10, 0x02]), GIVEN[4]),
    ((0x326_3480, [0xe8, 0x6b, 0xa1, 0x10, 0x02]), GIVEN[4]),
    ((0x326_306e, [0xe8, 0x5d, 0x6c, 0x00, 0x00]), NEAR),
    ((0x326_4ddf, [0xe8, 0xec, 0x4e, 0x00, 0x00]), NEAR),
    ((0x326_5fe5, [0xe8, 0x76, 0x5e, 0x00, 0x00]), TAIL),
    ((0x326_37b9, [0xe8, 0x62, 0x4f, 0x44, 0xfd]), TAGGED),
];

/// "Find or make the geometry", "add an instance", "near", the walk's last function, the row of the tagged kinds.
const GEOMETRY: usize = 0x29_1a00;
const INSTANCE: usize = 0x4e9_3bd0;
const NEAR: usize = 0x326_9cd0;
const TAIL: usize = 0x326_be60;
const TAGGED: usize = 0x6a_8720;
/// The function that does a whole record of an arm, in the order of [`hayt_rt_gather::entry::Unported`].
const GIVEN: [usize; 7] = [0x326_6d10, 0x6a_8870, 0x515_f6e0, 0x326_8480, 0x536_d5f0, 0x326_8d30, 0x326_94e0];
#[cfg(test)]
pub(super) const WALK: usize = 0x326_1fd0;

/// What else must be there: the call of the task that walks, a store to a byte among the scene's numbers, whose
/// displacement ties the data to the code, and the title's own 1.0.
const KNOWN: [(usize, &[u8]); 3] = [
    (0x93_cd9c, &[0xe8, 0xef, 0x24, 0xdb, 0x00]),
    (0x325_ede1, &[0x88, 0x05, 0xcb, 0xea, 0x1a, 0x05]),
    (0x5fc_6ed8, &1.0f32.to_le_bytes()),
];

/// The first place whose bytes are not the ones expected.
pub(super) fn other(is: impl Fn(usize, &[u8]) -> bool) -> Option<usize> {
    let calls = CALLS.iter().map(|(call, _)| call).chain([&WALK_CALL]).map(|(at, code)| (*at, &code[..]));
    calls.chain(KNOWN).find(|&(at, code)| !is(at, code)).map(|(at, _)| at)
}

/// The addresses, made of the offsets below and the image's base.
macro_rules! places {
    ($($name:ident = $at:expr,)*) => {
        #[derive(Clone, Copy)]
        pub(super) struct Places {
            pub(super) geometry: usize,
            pub(super) instance: usize,
            pub(super) near: usize,
            pub(super) tail: usize,
            pub(super) tagged: usize,
            pub(super) given: [usize; 7],
            $(pub(super) $name: usize,)*
        }

        impl Places {
            pub(super) fn at(base: usize) -> Self {
                Self {
                    geometry: base + GEOMETRY,
                    instance: base + INSTANCE,
                    near: base + NEAR,
                    tail: base + TAIL,
                    tagged: base + TAGGED,
                    given: GIVEN.map(|at| base + at),
                    $($name: base + $at,)*
                }
            }
        }

        /// An image that ends before this is not the known one.
        pub(super) const END: usize = {
            let (all, mut end, mut i) = ([$($at,)*], 0usize, 0);
            while i < all.len() {
                if all[i] > end {
                    end = all[i];
                }
                i += 1;
            }
            end + 0x100
        };
    };
}

places! {
    // Functions the look asks: they only read.
    tan = 0x5f4_0840,
    handle_flag = 0x4e3_e340,
    level_for = 0x52e_c9d0,
    model_test_a = 0x4ec_8070,
    model_test_b = 0x4ec_aff0,
    kind9_pool = 0x4e9_29d0,
    kind9_second = 0x4e4_c850,
    body_picture = 0x173_6b20,
    body_frame = 0x261_df20,
    strand_room = 0x554_f7c0,
    part_near = 0x4e5_1ee0,
    part_far = 0x4e5_1ed0,
    // Functions the commit calls.
    build_record = 0x4ee_0570,
    entity_record = 0x509_4fa0,
    tag_row = 0x531_0dd0,
    touch = 0x4e8_9f90,
    touch_second = 0x4e2_f880,
    height_place = 0x4e9_4180,
    kind_record = 0x6a_87c0,
    pool_room = 0x4ee_01b0,
    body_geometry_own_fn = 0x326_b1e0,
    body_geometry_fn = 0x552_d4c0,
    curve = 0x4da_cf70,
    mark = 0x261_ee30,
    grow_marked_rows = 0x5d4_2850,
    // The image's numbers and the title's globals, or the pointers to its tables.
    frame = 0x77a_e494,
    camera = 0x840_d8d0,
    camera_cell = 0x840_d8c0,
    fade = 0x6ad_b3c4,
    switches = 0x840_d8e1,
    scales = 0xab4_a400,
    cell = 0x615_a290,
    one = 0x5fc_6ed8,
    cell_weights = 0x615_9c90,
    cell_back = 0x615_ad78,
    row1 = 0x615_9bc0,
    row2 = 0x615_afb0,
    height_step = 0x615_9c28,
    piece_switch = 0x840_dc58,
    heights = 0x840_6468,
    heights_count = 0x840_647a,
    body_axis = 0x8fd_bdb0,
    strand_count = 0x840_647c,
    marked_count = 0x840_647e,
    marked_on = 0x840_d8e3,
    entity_records = 0x840_6440,
    scene_geometry = 0x840_db40,
    build_word = 0x840_d918,
    body_geometry = 0x840_dbc0,
    marked_list = 0x840_63e8,
    marked_rows = 0x840_d890,
    mark_scale = 0x615_b98c,
    head_owner = 0x856_26b0,
    head_words = 0x616_de60,
    head_list = 0x840_6390,
    head_base = 0xa94_3aa0,
    build_records = 0x840_63d8,
    cleared_word = 0x840_db58,
    kept_heap = 0x840_63e0,
    heights_halves = 0x840_6460,
    geometry_tables = 0x840_d850,
    geometry_current = 0x840_d8a8,
}

/// Slots of an entity's class (offsets in its table of functions), and of a part's.
pub(super) mod slot {
    pub const MATRIX: usize = 0xa0;
    pub const BOUNDS: usize = 0xb0;
    pub const CENTRE: usize = 0xc0;
    pub const SHAPE_SWITCH: usize = 0xe0;
    pub const SHAPE: usize = 0xf8;
    pub const SHAPE_OTHER: usize = 0x100;
    pub const FADE: usize = 0x178;
    pub const PART_DRAWN: usize = 0x60;
    pub const PART_TYPE: usize = 0x68;
}

/// In the record of a kind 9 entity's pool: what the second question is asked with.
pub(super) const KIND9_KEY_AT: usize = 0x58;
pub(super) const KIND9_FLAGS_AT: usize = 0x84;
/// In the title's heap of kept build records: where it begins.
const KEPT_HEAP_BEGIN_AT: u64 = 0x20;

impl Places {
    /// What the walk reads outside the scene, read now.
    pub(super) fn world<M: Memory>(&self, m: &M) -> World {
        let at = |a: usize| a as u64;
        World {
            frame: m.u32(at(self.frame)),
            camera: m.v4(at(self.camera)),
            camera_cell: m.bytes(at(self.camera_cell)),
            fade: m.v4(at(self.fade)),
            switches: m.bytes(at(self.switches)),
            scales: at(self.scales),
            cell: m.f32(at(self.cell)),
            one: m.f32(at(self.one)),
            cell_weights: m.v4(at(self.cell_weights)),
            cell_back: m.f32(at(self.cell_back)),
            height_step: m.f32(at(self.height_step)),
            piece_switch: m.u8(at(self.piece_switch)),
            heights: at(self.heights),
            heights_count: at(self.heights_count),
            body_axis: m.v4(at(self.body_axis)),
            strand_count: at(self.strand_count),
            marked_count: at(self.marked_count),
            marked_on: at(self.marked_on),
            entity_records: at(self.entity_records),
            scene_geometry: at(self.scene_geometry),
            build_word: at(self.build_word),
            body_geometry: at(self.body_geometry),
            marked_list: at(self.marked_list),
            marked_rows: at(self.marked_rows),
            mark_scale: m.f32(at(self.mark_scale)),
            head_owner: at(self.head_owner),
            head_words: at(self.head_words),
            head_list: at(self.head_list),
            head_base: at(self.head_base),
            build_records: at(self.build_records),
            cleared_word: at(self.cleared_word),
            kept_records: match m.u64(at(self.kept_heap)) {
                0 => 0,
                heap => m.u64(heap + KEPT_HEAP_BEGIN_AT),
            },
            heights_halves: at(self.heights_halves),
            geometry_tables: at(self.geometry_tables),
            geometry_current: at(self.geometry_current),
            row1: [m.f32(at(self.row1)), m.f32(at(self.row1) + 4)],
            row2: [m.i32(at(self.row2)), m.i32(at(self.row2) + 4)],
        }
    }
}
