//! `OMSetDepthBounds` on the Metal path: a sample is dropped where the depth already in the buffer is outside the
//! range. Metal has the test from Apple family 10 (M5) on; elsewhere the bridge leaves it out (bridge/metal/depth-bounds.h).

/// The range every stored depth is within: no test. What a list has after its creation or reset, and a pass begins with.
pub(crate) const OFF: [f32; 2] = [0.0, 1.0];

/// The range as Metal takes it: NaN is 0, as the D3D12 runtime makes it, and both ends are within 0..1. A range with
/// its ends the wrong way round, which no depth is in, is always (1, 0).
pub(crate) fn range(min: f32, max: f32) -> [f32; 2] {
    let [min, max] = [min, max].map(|v| if v.is_nan() { 0.0 } else { v });
    if min > max {
        return [1.0, 0.0];
    }
    // Adding 0 makes -0 a 0, so equal bounds are equal bits.
    [min, max].map(|v| v.clamp(0.0, 1.0) + 0.0)
}

/// The range a draw runs with: the list's (`set`), where its pipeline has the test and there is a depth to test
/// (without one every sample passes).
pub(crate) fn of_draw(test: bool, depth: bool, set: [f32; 2]) -> [f32; 2] {
    if test && depth { set } else { OFF }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_range_is_cut_to_what_metal_takes() {
        assert_eq!(range(f32::NAN, 0.5), [0.0, 0.5]);
        assert_eq!(range(-1.0, 2.0), OFF);
        assert_eq!(range(-0.0, 1.0).map(f32::to_bits), OFF.map(f32::to_bits));
        assert_eq!(range(0.5, 0.5), [0.5, 0.5]);
        for (min, max) in [(0.75, 0.25), (3.0, 2.0), (0.5, f32::NAN)] {
            assert_eq!(range(min, max), [1.0, 0.0]);
        }
    }

    #[test]
    fn only_a_pipeline_with_the_test_over_a_depth_takes_the_range() {
        let set = [0.25, 0.5];
        assert_eq!(of_draw(true, true, set), set);
        assert_eq!(of_draw(false, true, set), OFF);
        assert_eq!(of_draw(true, false, set), OFF);
    }
}
