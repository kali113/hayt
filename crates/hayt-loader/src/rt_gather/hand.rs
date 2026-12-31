//! What the walk asks of the title and does through it: its functions, called on the walk's thread as the title's walk
//! calls them, and its memory.

use hayt_rt_gather::commit::{Hands, RECORD, REQUEST};
use hayt_rt_gather::entry::Unported;
use hayt_rt_gather::head::Tangent;
use hayt_rt_gather::mem::{Memory, Process};
use hayt_rt_gather::pieces::Geometry;
use hayt_rt_gather::title::Title;

use super::places::{KIND9_FLAGS_AT, KIND9_KEY_AT, Places, slot};

type GeometryFn = extern "system" fn(
    usize, usize, usize, usize, usize, usize, usize, usize, usize, usize, usize,
    usize, usize, usize, usize, usize, usize, usize, usize, usize, usize,
) -> usize;
type InstanceFn =
    extern "system" fn(usize, usize, usize, usize, usize, usize, usize, usize, usize, usize, usize, usize, usize) -> usize;
type GivenFn = extern "system" fn(usize, usize, usize, usize, usize, usize, usize, usize) -> usize;
type NearFn = extern "system" fn(usize, usize, usize, usize, usize, usize, usize, usize) -> usize;
type TailFn = extern "system" fn(usize) -> usize;
type TaggedFn = extern "system" fn(usize, usize, usize) -> usize;

/// A function of the title at `at` (absolute), as `F`.
///
/// # Safety
/// `at` is the address of a function of the title with the signature `F`,
/// one of [`Places`]'.
unsafe fn title<F: Copy>(at: usize) -> F {
    debug_assert_eq!(size_of::<F>(), size_of::<usize>());
    // SAFETY: by contract.
    unsafe { std::mem::transmute_copy(&at) }
}

/// Room the title's getters write whole rows into with aligned stores.
#[repr(C, align(16))]
struct Rows([[f32; 4]; 4]);

/// The title's pure functions, asked on the thread that runs its walk.
pub(super) struct Asked(&'static Places);

impl Asked {
    /// # Safety
    /// The calling thread stands in the title's walk, and `places` are its image's.
    pub(super) unsafe fn new(places: &'static Places) -> Self {
        Self(places)
    }

    /// The function at `slot` of the class of `entity`.
    ///
    /// # Safety
    /// `entity` is a live entity of the title.
    unsafe fn slot(entity: u64, slot: usize) -> usize {
        // SAFETY: by contract; an entity begins with its class's table.
        unsafe { (((entity as *const usize).read() + slot) as *const usize).read() }
    }

    fn rows(&self, entity: u64, slot: usize) -> Rows {
        let mut out = Rows([[0.0; 4]; 4]);
        // SAFETY: the look asks for live entities only; the getter of every class
        // writes its answer into the room given and nothing else.
        unsafe {
            let f: unsafe extern "system" fn(u64, *mut Rows) = std::mem::transmute(Self::slot(entity, slot));
            f(entity, &mut out);
        }
        out
    }

    fn word(&self, entity: u64, slot: usize) -> u64 {
        // SAFETY: as `rows`; these getters only answer.
        unsafe {
            let f: unsafe extern "system" fn(u64) -> u64 = std::mem::transmute(Self::slot(entity, slot));
            f(entity)
        }
    }
}

impl Tangent for Asked {
    fn tan(&self, radians: f32) -> f32 {
        // SAFETY: the title's `tanf`, set from the verified row.
        unsafe { std::mem::transmute::<usize, unsafe extern "C" fn(f32) -> f32>(self.0.tan)(radians) }
    }
}

impl Title for Asked {
    fn centre(&self, entity: u64) -> [f32; 4] {
        self.rows(entity, slot::CENTRE).0[0]
    }
    fn matrix(&self, entity: u64) -> [[f32; 4]; 4] {
        self.rows(entity, slot::MATRIX).0
    }
    fn bounds(&self, entity: u64) -> [[f32; 4]; 4] {
        self.rows(entity, slot::BOUNDS).0
    }
    fn body_picture(&self, id: u32) -> u64 {
        let mut out = [0u64; 3];
        // SAFETY: a search of the title's tables that fills the room given and writes
        // nothing else.
        unsafe {
            let f = std::mem::transmute::<usize, unsafe extern "system" fn(*mut [u64; 3], u32) -> usize>(self.0.body_picture);
            f(&mut out, id);
        }
        out[0]
    }
    fn body_frame(&self, rows: &[[f32; 4]; 4], axis: [f32; 4], place: [f32; 4], n: [f32; 5], turn: u32, number: u32) -> [[f32; 4]; 4] {
        type Frame = unsafe extern "system" fn(*mut Rows, *const Rows, *const Rows, *const Rows, f32, f32, f32, u32, u32, f32, f32);
        let one = |v: [f32; 4]| Rows([v, [0.0; 4], [0.0; 4], [0.0; 4]]);
        let (mut out, rows, axis, place) = (Rows([[0.0; 4]; 4]), Rows(*rows), one(axis), one(place));
        // SAFETY: the function and its callees only read what they are
        // given and the title's constants and fill the answer (contract);
        // the rows and the axis are aligned as it reads them.
        unsafe { std::mem::transmute::<usize, Frame>(self.0.body_frame)(&mut out, &rows, &axis, &place, n[0], n[1], n[2], turn, number, n[3], n[4]) };
        out.0
    }
    fn strand_room(&self) -> u32 {
        // SAFETY: a constant of the process, read through the title's own
        // function.
        unsafe { std::mem::transmute::<usize, unsafe extern "system" fn() -> u32>(self.0.strand_room)() }
    }
    fn fade(&self, entity: u64) -> [f32; 4] {
        self.rows(entity, slot::FADE).0[0]
    }
    fn shape_switch(&self, entity: u64) -> bool {
        self.word(entity, slot::SHAPE_SWITCH) as u8 != 0
    }
    fn shape_other(&self, entity: u64) -> u64 {
        self.word(entity, slot::SHAPE_OTHER)
    }
    fn shape(&self, entity: u64) -> u64 {
        self.word(entity, slot::SHAPE)
    }
    fn kind9_record(&self, id: u32) -> u64 {
        // SAFETY: two pure functions of the title, set from the verified
        // row; the walk asks them the same way for the same entity.
        unsafe {
            let record = std::mem::transmute::<usize, unsafe extern "system" fn(u32) -> usize>(self.0.kind9_pool)(id);
            if record == 0 {
                return 0;
            }
            let key = ((record + KIND9_KEY_AT) as *const u32).read_unaligned();
            let flags = ((record + KIND9_FLAGS_AT) as *const u8).read();
            std::mem::transmute::<usize, unsafe extern "system" fn(u32, u8) -> u64>(self.0.kind9_second)(key, flags)
        }
    }
    fn model_test_a(&self, model: u64, flag: u8) -> bool {
        // SAFETY: a pure function of the title, set from the verified row.
        unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(u64, u8) -> u8>(self.0.model_test_a)(model, flag) != 0 }
    }
    fn model_test_b(&self, model: u64, flag: u8) -> u8 {
        // SAFETY: as above.
        unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(u64, u8) -> u8>(self.0.model_test_b)(model, flag) }
    }
    fn handle_flag(&self, handle: u32) -> u32 {
        // SAFETY: as above.
        unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(u32) -> u32>(self.0.handle_flag)(handle) }
    }
    fn part_drawn(&self, part: u64) -> bool {
        self.word(part, slot::PART_DRAWN) as u8 != 0
    }
    fn part_type(&self, part: u64) -> u32 {
        self.word(part, slot::PART_TYPE) as u32
    }
    fn part_model(&self, part: u64, far: bool) -> u64 {
        let at = if far { self.0.part_far } else { self.0.part_near };
        // SAFETY: a pure function of the title, set from the verified row,
        // for a part of a live composite; the composite function asks it
        // the same way.
        unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(u64) -> u64>(at)(part) }
    }
    fn level_for(&self, mask: u32, levels: u64) -> u32 {
        // SAFETY: as above.
        unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(u32, u64) -> u32>(self.0.level_for)(mask, levels) }
    }
}

/// Room the title's functions read and fill with aligned moves.
#[repr(C, align(32))]
struct Aligned<T>(T);

/// The title's functions and memory, on the thread that runs the walk.
pub(super) struct Hand {
    m: Process,
    places: &'static Places,
}

impl Hand {
    /// # Safety
    /// The calling thread stands in the title's walk: it may read and write
    /// what that walk does, and `places` are its image's.
    pub(super) unsafe fn new(places: &'static Places) -> Self {
        // SAFETY: by contract.
        Self { m: unsafe { Process::new() }, places }
    }
}

impl Memory for Hand {
    #[inline(always)]
    fn bytes<const N: usize>(&self, at: u64) -> [u8; N] {
        self.m.bytes(at)
    }
    #[inline(always)]
    fn ask(&self, at: u64) {
        self.m.ask(at);
    }
}

impl Hands for Hand {
    fn write(&mut self, at: u64, bytes: &[u8]) {
        // SAFETY: the commit writes where the title's walk writes: its
        // globals and the records its functions answered with, on the
        // walk's thread, in the walk's place.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
    }
    fn build_record(&mut self, request: &mut [u8; REQUEST], out: &mut [u8; RECORD], third: u32, fourth: u32, fifth: u32, sixth: u8) {
        let (mut asked, mut made) = (Aligned(*request), Aligned([0u8; 0x80]));
        // SAFETY: the title's function, called as the walk's head calls it:
        // it reads the request and fills the record.
        unsafe {
            let f: extern "system" fn(*mut u8, *mut u8, u32, u32, u32, u8) -> usize = title(self.places.build_record);
            f(asked.0.as_mut_ptr(), made.0.as_mut_ptr(), third, fourth, fifth, sixth);
        }
        *request = asked.0;
        out.copy_from_slice(&made.0[..RECORD]);
    }
    fn given(&mut self, arm: Unported, scene: u64, record: u64, rest: [u64; 6]) -> u32 {
        // SAFETY: the title's function of this arm, of [`Places`]; the
        // slots stand in the arms' own order.
        let f: GivenFn = unsafe { title(self.places.given[arm as usize]) };
        let [a3, a4, a5, a6, a7, a8] = rest.map(|x| x as usize);
        f(scene as usize, record as usize, a3, a4, a5, a6, a7, a8) as u32
    }
    fn scene_instance(&mut self, scene: u64, record: [u64; 3], geometry: u64) -> u32 {
        let (record, rows) = (Aligned(record), Aligned([[0u8; 16]; 4]));
        self.instance(scene, &raw const record.0 as u64, geometry, &rows.0, 0, 0, 0x40, 0, 0, [0; 4])
    }
    fn tail(&mut self, scene: u64) {
        // SAFETY: the walk's last function, of [`Places`].
        let f: TailFn = unsafe { title(self.places.tail) };
        f(scene as usize);
    }
    fn geometry(&mut self, scene: u64, entity: u64, piece: u64, a: &Geometry, local: &mut u16) -> u64 {
        // SAFETY: "find or make the geometry", of [`Places`], with the
        // closure's arguments.
        let f: GeometryFn = unsafe { title(self.places.geometry) };
        f(
            scene as usize, entity as usize, piece as usize, a.level as usize, &raw mut *local as usize, a.v528 as usize, a.v530 as usize,
            a.flags as usize, a.a9 as usize, a.which as usize, a.v318 as usize, a.v5a8 as usize, 0, 0, 0, a.attached as usize,
            a.counted as usize, a.a18.into(), a.bit56.into(), a.a20.into(), a.a21 as usize,
        ) as u64
    }
    fn instance(&mut self, scene: u64, record: u64, geometry: u64, rows: &[[u8; 16]; 4], a5: u32, a6: u8, mask: u8, a8: u32, a9: u64, last: [u8; 4]) -> u32 {
        let rows = Aligned(*rows);
        // SAFETY: "add an instance", of [`Places`].
        let f: InstanceFn = unsafe { title(self.places.instance) };
        let [a10, a11, a12, a13] = last.map(usize::from);
        f(scene as usize, record as usize, geometry as usize, &raw const rows.0 as usize, a5 as usize, a6.into(), mask.into(), a8 as usize, a9 as usize, a10, a11, a12, a13) as u32
    }
    fn near(&mut self, scene: u64, record: u64, a3: u32, a4: u32, a5: u16, a6: u32, out: Option<&mut u32>, a8: u8) -> bool {
        let out = out.map_or(0, |out| &raw mut *out as usize);
        // SAFETY: the "near" function, of [`Places`].
        let f: NearFn = unsafe { title(self.places.near) };
        f(scene as usize, record as usize, a3 as usize, a4 as usize, a5.into(), a6 as usize, out, a8.into()) as u8 != 0
    }
    fn entity_record(&mut self, entity: u64) -> u64 {
        // SAFETY: the title's function from the walk's row, as the walk calls it.
        unsafe { title::<extern "system" fn(u64) -> u64>(self.places.entity_record)(entity) }
    }
    fn tag_row(&mut self, entity: u64) {
        // SAFETY: as above.
        unsafe { title::<extern "system" fn(u64) -> usize>(self.places.tag_row)(entity) };
    }
    fn touch(&mut self, table: u64, second_form: bool) {
        let at = if second_form { self.places.touch_second } else { self.places.touch };
        // SAFETY: as above; the second argument is the walk's 0.
        unsafe { title::<extern "system" fn(u64, u32) -> usize>(at)(table, 0) };
    }
    fn height_place(&mut self, table: u64, key: i32) -> (u64, u32, bool) {
        #[repr(C)]
        struct Place {
            groups: u64,
            unused: u32,
            index: u32,
            made: u8,
        }
        let mut place = Aligned(Place { groups: 0, unused: 0, index: 0, made: 0 });
        // SAFETY: as above: the table, room for the answer, the key.
        unsafe { title::<extern "system" fn(u64, *mut Place, *const i32) -> usize>(self.places.height_place)(table, &raw mut place.0, &raw const key) };
        (place.0.groups, place.0.index, place.0.made == 1)
    }
    fn kind_record(&mut self, record: u64, pointer: u64, count: u32) {
        // SAFETY: as above; the fourth argument is the closure's 0.
        unsafe { title::<extern "system" fn(u64, u64, u32, u32) -> usize>(self.places.kind_record)(record, pointer, count, 0) };
    }
    fn handle_flag(&self, handle: u32) -> u32 {
        // SAFETY: a pure function of the title, as the look asks it.
        unsafe { title::<extern "system" fn(u32) -> u32>(self.places.handle_flag)(handle) }
    }
    fn tagged(&mut self, entity: u64, pointer: u64, count: u32) -> bool {
        // SAFETY: the title's row, of [`Places`].
        let f: TaggedFn = unsafe { title(self.places.tagged) };
        f(entity as usize, pointer as usize, count as usize) as u8 != 0
    }
    fn pool_room(&self) -> u32 {
        // SAFETY: a number of the thread's kind, read through the title's own function.
        unsafe { title::<extern "system" fn() -> u32>(self.places.pool_room)() }
    }
    fn body_geometry(&mut self, entity: u64, body: u64, own: bool) -> u64 {
        let at = if own { self.places.body_geometry_own_fn } else { self.places.body_geometry_fn };
        // SAFETY: the title's function from the walk's row, as the walk calls it.
        unsafe { title::<extern "system" fn(u64, u64) -> u64>(at)(entity, body) }
    }
    fn curve(&self, kind: u8, size: f32, distance: f32) -> f32 {
        // SAFETY: as above: a byte and two floats, a float back.
        unsafe { title::<extern "system" fn(u8, f32, f32) -> f32>(self.places.curve)(kind, size, distance) }
    }
    fn mark(&mut self, body: u64, word: u32, number: u32) {
        let pair = [word, number];
        // SAFETY: as above: the body and a pair of dwords.
        unsafe { title::<extern "system" fn(u64, *const [u32; 2]) -> usize>(self.places.mark)(body, &raw const pair) };
    }
    fn grow_marked_rows(&mut self, capacity: u32) {
        // SAFETY: as above.
        unsafe { title::<extern "system" fn(u32) -> usize>(self.places.grow_marked_rows)(capacity) };
    }
}
