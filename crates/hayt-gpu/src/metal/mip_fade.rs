//! mac: a streamed texture's sharper levels come in over [`TIME`] rather than
//! in one frame (`HAYT_TEXTURE_FADE`, on). Adapted from earlier
//! GPL-3.0-or-later projects (see NOTICE).
//!
//! Only the mip handles fade (`crate::mips`: the textures the title streams).
//! A handle's texture that brings finer levels holds them all already (the
//! old ones are copied into it on the card), so nothing of the old texture is
//! kept: each view of the handle takes a LOD clamp (`ResourceMinLODClamp`, as
//! translated shaders apply it at every sample) that starts at the level shown
//! before and falls to the view's own over [`TIME`]. `Load` and `Gather` take
//! no clamp and read the new level at once. A coarser level set ends the fade.
//!
//! This file is the arithmetic and the book of the fades going; the slots are
//! `crate::metal::mipcard`'s.

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// How long a finer level takes to come in.
pub(crate) const TIME: Duration = Duration::from_millis(250);
/// The most handles fading at once: what comes in past this comes in one
/// frame, as without the fade. Bounds the CPU time of the writes each frame.
pub(crate) const MOST: usize = 256;
/// A fade whose last clamp could not be written is dropped this long after it
/// ran out.
pub(crate) const GIVE_UP: Duration = Duration::from_secs(2);
/// How long what a released handle showed is remembered for the next level
/// set of the same texture: the title may release the old one before the new
/// one is shown.
const REMEMBERED: Duration = Duration::from_millis(500);

/// One handle's fade, from title level `from` (may be between two) to `to`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fade {
    from: f32,
    to: u32,
    began: Instant,
}

impl Fade {
    /// The finest title level its views show at `now`; none once it ran out.
    pub(crate) fn floor(&self, now: Instant) -> Option<f32> {
        let t = now.saturating_duration_since(self.began);
        (t < TIME).then(|| self.from + (self.to as f32 - self.from) * (t.as_secs_f32() / TIME.as_secs_f32()))
    }

    /// Whether it ran out so long ago that it is dropped, written or not.
    pub(crate) fn overdue(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.began) >= TIME + GIVE_UP
    }
}

/// The fades going, and what released handles showed (by the title's texture).
#[derive(Default)]
pub(crate) struct Book {
    going: HashMap<u64, Fade>,
    left: HashMap<u64, (f32, Instant)>,
}

impl Book {
    /// `handle` shows levels from `to` on where `from` was the finest shown
    /// before: a fade if that is finer and there is room, else none (and any
    /// fade it had ends). Whether one began, `Err` if only for want of room.
    pub(crate) fn begin(&mut self, handle: u64, from: f32, to: u32, now: Instant) -> Result<bool, ()> {
        self.going.remove(&handle);
        if from - (to as f32) < 1.0 / 256.0 {
            return Ok(false);
        }
        if self.going.len() >= MOST {
            return Err(());
        }
        self.going.insert(handle, Fade { from, to, began: now });
        Ok(true)
    }

    /// The finest title level a view of `handle` may show at `now` (0: any).
    pub(crate) fn floor(&self, handle: u64, now: Instant) -> f32 {
        self.going.get(&handle).and_then(|f| f.floor(now)).unwrap_or(0.0)
    }

    pub(crate) fn end(&mut self, handle: u64) {
        self.going.remove(&handle);
    }

    pub(crate) fn going(&self) -> impl Iterator<Item = (u64, Fade)> + '_ {
        self.going.iter().map(|(&h, &f)| (h, f))
    }

    pub(crate) fn len(&self) -> usize {
        self.going.len()
    }

    /// The handle that showed texture `ident` from `level` was released.
    pub(crate) fn leave(&mut self, ident: u64, level: f32, now: Instant) {
        if self.left.len() >= 1024 {
            self.left.retain(|_, (_, at)| now.saturating_duration_since(*at) < REMEMBERED);
            if self.left.len() >= 1024 {
                self.left.clear();
            }
        }
        self.left.insert(ident, (level, now));
    }

    /// What texture `ident` showed when its handle was released just now.
    pub(crate) fn recall(&mut self, ident: u64, now: Instant) -> Option<f32> {
        let (level, at) = self.left.remove(&ident)?;
        (now.saturating_duration_since(at) < REMEMBERED).then_some(level)
    }
}

/// The title's own `ResourceMinLODClamp` of a shader-resource view's
/// description words, in the texture's levels (0: none).
pub(crate) fn title_clamp(d: &[u32]) -> f32 {
    // By view dimension, the word the clamp is in.
    let at = match d.get(1) {
        Some(2 | 8 | 9) => 6,
        Some(4) => 7,
        Some(3 | 10) => 8,
        Some(5) => 9,
        _ => return 0.0,
    };
    let clamp = d.get(at).map_or(0.0, |&w| f32::from_bits(w));
    if clamp.is_finite() && clamp > 0.0 { clamp } else { 0.0 }
}

/// A texture entry's metadata word for a view starting at level `level`, with
/// the title's clamp `title` and the fade's `floor` (all in the texture's
/// levels): the coarser of the two clamps, counted from the view's start.
pub(crate) fn clamp_bits(title: f32, level: u32, floor: f32) -> u32 {
    let clamp = title.max(floor) - level as f32;
    if clamp > 0.0 { clamp.to_bits() } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fade_falls_to_the_new_level_in_a_quarter_second() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut book = Book::default();
        assert_eq!(book.begin(1, 3.0, 0, start), Ok(true));
        assert_eq!(book.floor(1, at(0)), 3.0);
        assert_eq!(book.floor(1, at(125)), 1.5);
        assert!(book.floor(1, at(249)) > 0.0);
        assert_eq!(book.floor(1, at(250)), 0.0);
        assert_eq!(book.floor(2, at(0)), 0.0, "another handle has none");
        let (_, fade) = book.going().next().unwrap();
        assert!(fade.floor(at(250)).is_none() && !fade.overdue(at(250)));
        assert!(fade.overdue(at(250) + GIVE_UP));
    }

    #[test]
    fn only_finer_levels_fade_and_no_more_than_the_cap() {
        let now = Instant::now();
        let mut book = Book::default();
        assert_eq!(book.begin(1, 2.0, 2, now), Ok(false));
        assert_eq!(book.begin(1, 1.0, 3, now), Ok(false), "coarser");
        for h in 0..MOST as u64 {
            assert_eq!(book.begin(h, 4.0, 1, now), Ok(true));
        }
        assert_eq!(book.begin(MOST as u64, 4.0, 1, now), Err(()));
        assert_eq!(book.len(), MOST);
        assert_eq!(book.begin(0, 2.0, 1, now), Ok(true), "a fading handle begins again within the cap");
        assert_eq!(book.begin(0, 1.0, 4, now), Ok(false));
        assert_eq!(book.len(), MOST - 1, "a coarser level set ends its fade");
    }

    #[test]
    fn a_released_handle_is_remembered_once_and_briefly() {
        let now = Instant::now();
        let mut book = Book::default();
        book.leave(7, 3.0, now);
        assert_eq!(book.recall(7, now + Duration::from_millis(20)), Some(3.0));
        assert_eq!(book.recall(7, now + Duration::from_millis(20)), None);
        book.leave(8, 3.0, now);
        assert_eq!(book.recall(8, now + REMEMBERED), None);
        for ident in 0..5000 {
            book.leave(ident, 1.0, now);
        }
        assert!(book.left.len() <= 1024);
    }

    #[test]
    fn the_clamp_is_counted_from_the_views_first_level() {
        let f = f32::from_bits;
        assert_eq!(f(clamp_bits(0.0, 1, 2.5)), 1.5);
        assert_eq!(clamp_bits(0.0, 3, 2.5), 0, "a view starting coarser than the floor takes none");
        assert_eq!(f(clamp_bits(4.0, 1, 2.5)), 3.0, "the title's stricter clamp stays");
        assert_eq!(f(clamp_bits(4.0, 1, 0.0)), 3.0);
        assert_eq!(clamp_bits(0.0, 0, 0.0), 0);
        let c = 2.0f32.to_bits();
        assert_eq!(title_clamp(&[98, 4, 0, 0, 0, 9, 0, c, 0, 0]), 2.0);
        assert_eq!(title_clamp(&[98, 5, 0, 0, 0, 9, 0, 1, 0, c]), 2.0);
        assert_eq!(title_clamp(&[98, 8, 0, 0, 0, 9, c, 0, 0, 0]), 2.0);
        assert_eq!(title_clamp(&[98, 10, 0, 0, 0, 9, 0, 0, c, 0]), 2.0);
        assert_eq!(title_clamp(&[98, 6, 0, 0, 0, 9, c, c, c, c]), 0.0, "no mips, no clamp");
        assert_eq!(title_clamp(&[98, 4, 0, 0, 0, 9, 0, f32::NAN.to_bits(), 0, 0]), 0.0);
    }
}
