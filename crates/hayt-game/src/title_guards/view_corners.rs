//! The title turns a point of the screen into its near and far points in the
//! world by multiplying the view's three matrices and inverting the product,
//! all in single precision, where the far point lands some hundred units
//! aside, differently at each step of the camera. The planes through those
//! points are the sides of the view that objects are held against, so one near
//! the edge can go missing for a frame. The same from the same matrices, in
//! double precision. Adapted from earlier GPL-3.0-or-later projects (see
//! NOTICE).

#[cfg(any(windows, test))]
use super::asm::Code;
#[cfg(windows)]
use super::{Print, Site, Title, print};
#[cfg(all(test, not(windows)))]
use super::Site;

/// The title's function, whole: `(view, x, y, near, far)`.
#[cfg(windows)]
const CORNER: Print = print(0x55C_A220, 964, 0x68D2_8A9C_42A0_3122);
/// Its first instruction: `sub rsp, 88h`.
#[cfg(any(windows, test))]
const ENTRY: Site = Site { at: 0x55C_A220, bytes: &[0x48, 0x81, 0xEC, 0x88, 0x00, 0x00, 0x00] };

/// The view's matrices, rows of a row vector's product: world to camera,
/// camera to clip space, clip space to pixels.
const MATRICES: [usize; 3] = [0x40, 0x80, 0x200];

type Matrix = [[f64; 4]; 4];

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|row| std::array::from_fn(|column| (0..4).map(|k| a[row][k] * b[k][column]).sum()))
}

/// The inverse but for its scale, which a point's division by `w` takes out:
/// the transposed cofactors.
fn adjugate(m: &Matrix) -> Matrix {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            // Without row `column` and column `row`.
            let rows: [usize; 3] = std::array::from_fn(|i| i + usize::from(i >= column));
            let columns: [usize; 3] = std::array::from_fn(|i| i + usize::from(i >= row));
            let at = |i: usize, j: usize| m[rows[i]][columns[j]];
            let minor = at(0, 0) * (at(1, 1) * at(2, 2) - at(1, 2) * at(2, 1))
                - at(0, 1) * (at(1, 0) * at(2, 2) - at(1, 2) * at(2, 0))
                + at(0, 2) * (at(1, 0) * at(2, 1) - at(1, 1) * at(2, 0));
            if (row + column) % 2 == 0 { minor } else { -minor }
        })
    })
}

/// The world's points at depth 0 and 1 under the pixel `x`, `y`. A view
/// without an inverse gives no number, as with the title.
fn points(matrices: [[[f32; 4]; 4]; 3], x: f32, y: f32) -> [[f32; 4]; 2] {
    let [camera, lens, screen] = matrices.map(|m| m.map(|row| row.map(f64::from)));
    let back = adjugate(&product(&product(&camera, &lens), &screen));
    [0.0, 1.0].map(|depth| {
        let at: [f64; 4] = std::array::from_fn(|k| {
            f64::from(x) * back[0][k] + f64::from(y) * back[1][k] + depth * back[2][k] + back[3][k]
        });
        std::array::from_fn(|k| (at[k] / at[3]) as f32)
    })
}

/// In place of the title's function.
///
/// # Safety
/// `view` is a view of the title's, with the three matrices; `near` and `far`
/// take a point each.
#[cfg(any(windows, test))]
unsafe extern "system" fn corner(view: *const u8, x: f32, y: f32, near: *mut [f32; 4], far: *mut [f32; 4]) {
    // SAFETY: by contract.
    unsafe {
        let [at_near, at_far] = points(MATRICES.map(|at| view.add(at).cast::<[[f32; 4]; 4]>().read_unaligned()), x, y);
        near.write_unaligned(at_near);
        far.write_unaligned(at_far);
    }
}

/// At the function's start: [`corner`] with the same five arguments. The
/// title's function leaves rcx, rdx and r8 to r11 as they were and answers
/// `far` in rax, which its callers may count on: so does this.
#[cfg(any(windows, test))]
fn stub(corner: usize) -> Vec<u8> {
    let mut code = Code::default();
    code.add(&[0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53]); // push rcx, rdx, r8 to r11
    code.add(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 28h
    // mov rax, [rsp+80h]: the fifth argument, passed on at [rsp+20h]
    code.add(&[0x48, 0x8B, 0x84, 0x24, 0x80, 0, 0, 0, 0x48, 0x89, 0x44, 0x24, 0x20]);
    code.load([0x48, 0xB8], corner).add(&[0xFF, 0xD0]); // call
    code.add(&[0x48, 0x83, 0xC4, 0x28]); // add rsp, 28h
    code.add(&[0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59]); // pop r11 to r8, rdx, rcx
    code.add(&[0x48, 0x8B, 0x44, 0x24, 0x28, 0xC3]); // mov rax, [rsp+28h]; ret
    code.done()
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe {
        title.compare_prints(&[CORNER])?;
        change_code(title)
    }
}

/// # Safety
/// As [`super::install`], with [`CORNER`] compared.
#[cfg(windows)]
unsafe fn change_code(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&ENTRY]) }?;
    let stub = stub(corner as *const () as usize);
    // SAFETY: the function's first instruction, which no branch enters but at
    // its start; the stub returns to the function's caller.
    unsafe { hayt_loader::jump_stub(title.base + ENTRY.at, ENTRY.bytes, &stub) }.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDENTITY: [[f32; 4]; 4] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

    /// A row vector's projection with depth 0 at `near` and 1 at `far`.
    fn lens(near: f32, far: f32) -> [[f32; 4]; 4] {
        let range = far / (far - near);
        [[1.2, 0.0, 0.0, 0.0], [0.0, 2.1, 0.0, 0.0], [0.0, 0.0, range, 1.0], [0.0, 0.0, -near * range, 0.0]]
    }

    /// A camera turned by `yaw` and `pitch`, at `at`.
    fn camera(yaw: f32, pitch: f32, at: [f32; 3]) -> [[f32; 4]; 4] {
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let axes = [[cy, 0.0, -sy], [sy * sp, cp, cy * sp], [sy * cp, -sp, cy * cp]];
        let mut m = IDENTITY;
        for column in 0..3 {
            for row in 0..3 {
                m[row][column] = axes[column][row];
            }
            m[3][column] = -(0..3).map(|k| at[k] * axes[column][k]).sum::<f32>();
        }
        m
    }

    const SCREEN: [[f32; 4]; 4] =
        [[1280.0, 0.0, 0.0, 0.0], [0.0, -720.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1280.0, 720.0, 0.0, 1.0]];

    /// Where the pixel and depth of a world point lie.
    fn shown(matrices: &[[[f32; 4]; 4]; 3], point: [f32; 4]) -> [f64; 3] {
        let [a, b, c] = matrices.map(|m| m.map(|row| row.map(f64::from)));
        let all = product(&product(&a, &b), &c);
        let at: [f64; 4] = std::array::from_fn(|k| (0..4).map(|j| f64::from(point[j]) * all[j][k]).sum());
        [at[0] / at[3], at[1] / at[3], at[2] / at[3]]
    }

    #[test]
    fn the_adjugate_times_the_matrix_is_a_multiple_of_one() {
        let m: Matrix = [[2.0, 1.0, 0.0, 3.0], [0.5, -1.0, 2.0, 0.0], [4.0, 0.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0]];
        let one = product(&adjugate(&m), &m);
        let scale = one[0][0];
        assert!(scale != 0.0);
        for (row, values) in one.iter().enumerate() {
            for (column, value) in values.iter().enumerate() {
                let want = if row == column { scale } else { 0.0 };
                assert!((value - want).abs() < 1e-9, "{row} {column}");
            }
        }
    }

    /// [`points`]'s far point, with the product and the inverse in single
    /// precision, as the title works.
    fn far_in_single(matrices: &[[[f32; 4]; 4]; 3], x: f32, y: f32) -> [f32; 4] {
        type Single = [[f32; 4]; 4];
        let times = |a: &Single, b: &Single| -> Single {
            std::array::from_fn(|r| std::array::from_fn(|c| (0..4).map(|k| a[r][k] * b[k][c]).sum()))
        };
        let m = times(&times(&matrices[0], &matrices[1]), &matrices[2]);
        // Gauss and Jordan, with the largest element first.
        let mut left = m;
        let mut back = IDENTITY;
        for column in 0..4 {
            let pivot = (column..4).max_by(|&a, &b| left[a][column].abs().total_cmp(&left[b][column].abs())).unwrap();
            left.swap(column, pivot);
            back.swap(column, pivot);
            let scale = left[column][column];
            for k in 0..4 {
                left[column][k] /= scale;
                back[column][k] /= scale;
            }
            for row in (0..4).filter(|&row| row != column) {
                let by = left[row][column];
                for k in 0..4 {
                    left[row][k] -= by * left[column][k];
                    back[row][k] -= by * back[column][k];
                }
            }
        }
        let at: [f32; 4] = std::array::from_fn(|k| x * back[0][k] + y * back[1][k] + back[2][k] + back[3][k]);
        std::array::from_fn(|k| at[k] / at[3])
    }

    /// Over views as far from the world's origin as a city is wide, every far
    /// point comes back to the pixel it was asked for, and every near point
    /// lies at the camera. Single precision misses by far more.
    #[test]
    fn the_points_show_where_they_were_asked() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / 16_777_216.0
        };
        let (mut ours, mut single) = (0.0f64, 0.0f64);
        for _ in 0..2000 {
            let at = [next() * 16_000.0 - 8_000.0, next() * 16_000.0 - 8_000.0, next() * 1_000.0];
            let near = [0.05, 0.15, 0.5][(next() * 3.0) as usize % 3];
            let matrices = [camera(next() * 6.28, next() * 2.0 - 1.0, at), lens(near, 10_000.0), SCREEN];
            let (x, y) = (next() * 2560.0, next() * 1440.0);
            let [close, far] = points(matrices, x, y);
            assert_eq!((close[3], far[3]), (1.0, 1.0));
            assert!(close.iter().zip(at).all(|(a, b)| (a - b).abs() < near * 3.0), "{close:?} {at:?}");
            let miss = |point| {
                let back = shown(&matrices, point);
                (back[0] - f64::from(x)).hypot(back[1] - f64::from(y))
            };
            ours = ours.max(miss(far));
            single = single.max(miss(far_in_single(&matrices, x, y)));
        }
        println!("worst miss of a far point: {ours:.3} pixels, in single precision {single:.1}");
        assert!(ours < 1.0 && single > 10.0 * ours, "{ours} {single}");
    }

    #[test]
    fn a_view_without_an_inverse_gives_no_number() {
        let flat = [[[0.0f32; 4]; 4]; 3];
        assert!(points(flat, 1.0, 1.0).iter().flatten().all(|v| v.is_nan()));
    }

    #[cfg(windows)]
    #[test]
    fn the_function_is_answered_and_leaves_the_registers() {
        use crate::title_guards::testing::Image;
        assert!(stub(1).len() <= 96);
        let image = Image::new(&[&ENTRY]);
        image.refuses_other_code(&[&ENTRY], change_code);
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { change_code(image.title()) }.unwrap();
        // A caller that holds marks in rdx and r8 to r11 across the call, with
        // the view in rcx, the pixels in xmm1 and xmm2, and near and far from
        // rdx and r8: it answers rax less far, with what the marks are off by.
        let mut enter = vec![0x56, 0x57, 0x48, 0x83, 0xEC, 0x38]; // push rsi, rdi; sub rsp, 38h
        enter.extend([0x4C, 0x89, 0x44, 0x24, 0x20, 0x4C, 0x89, 0xC6]); // mov [rsp+20h], r8; mov rsi, r8
        enter.extend([0x49, 0x89, 0xD1, 0x48, 0x89, 0xCF]); // mov r9, rdx; mov rdi, rcx
        enter.extend([0x48, 0xBA]);
        enter.extend(0x1111u64.to_le_bytes()); // mov rdx, mark
        enter.extend([0x41, 0xB8, 0x22, 0x22, 0, 0, 0x41, 0xBA, 0x33, 0x33, 0, 0, 0x41, 0xBB, 0x44, 0x44, 0, 0]);
        enter.push(0xE8);
        let after = enter.len() + 4;
        let start = ENTRY.at - 0x100;
        enter.extend(((ENTRY.at - (start + after)) as u32).to_le_bytes());
        enter.extend([0x48, 0x29, 0xF0]); // sub rax, rsi
        enter.extend([0x48, 0x81, 0xEA, 0x11, 0x11, 0, 0, 0x48, 0x01, 0xD0]); // sub rdx, mark; add rax, rdx
        enter.extend([0x49, 0x81, 0xE8, 0x22, 0x22, 0, 0, 0x4C, 0x01, 0xC0]); // and r8
        enter.extend([0x49, 0x81, 0xEA, 0x33, 0x33, 0, 0, 0x4C, 0x01, 0xD0]); // and r10
        enter.extend([0x49, 0x81, 0xEB, 0x44, 0x44, 0, 0, 0x4C, 0x01, 0xD8]); // and r11
        enter.extend([0x48, 0x29, 0xF9, 0x48, 0x01, 0xC8]); // sub rcx, rdi; add rax, rcx
        enter.extend([0x48, 0x83, 0xC4, 0x38, 0x5F, 0x5E, 0xC3]); // add rsp, 38h; pop rdi, rsi; ret
        image.write(start, &enter);
        let mut view = [0u8; 0x240];
        let matrices = [camera(1.0, 0.3, [100.0, -50.0, 20.0]), lens(0.15, 10_000.0), SCREEN];
        for (at, matrix) in MATRICES.into_iter().zip(&matrices) {
            let bytes: Vec<u8> = matrix.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
            view[at..at + 64].copy_from_slice(&bytes);
        }
        let (mut near, mut far) = ([0.0f32; 4], [0.0f32; 4]);
        // SAFETY: the code written above: view in rcx, near in rdx, far in r8.
        let off = unsafe {
            let run: extern "system" fn(*const u8, *mut [f32; 4], *mut [f32; 4]) -> u64 =
                std::mem::transmute(image.base + start);
            // The pixels are the title's xmm1 and xmm2: whatever is there.
            run(view.as_ptr(), &mut near, &mut far)
        };
        assert_eq!(off, 0);
        assert_eq!((near[3], far[3]), (1.0, 1.0));
    }
}
