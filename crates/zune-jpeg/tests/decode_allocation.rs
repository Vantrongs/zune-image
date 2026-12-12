#[path = "common/grayscale.rs"]
mod grayscale;

use grayscale::constant_sequential_grayscale;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::{JpegDecoder, ScanlineStatus, ScanlineReadStatus};
use zune_core::options::DecoderOptions;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
    static ALLOCATED: Cell<u64> = const { Cell::new(0) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

// SAFETY: forwards to `System`, only counting.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(0, layout.size());
        // SAFETY: the caller's contract is `System`'s.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(0, layout.size());
        // SAFETY: the caller's contract is `System`'s.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(layout.size(), new_size);
        // SAFETY: the caller's contract is `System`'s.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count(layout.size(), 0);
        // SAFETY: `ptr` came from this allocator, which takes it from `System`.
        unsafe { System.dealloc(ptr, layout) };
    }
}

fn count(previous: usize, size: usize) {
    if COUNTING.try_with(Cell::get).unwrap_or(false) {
        ALLOCATED.set(ALLOCATED.get() + size as u64);
        let live = LIVE.get() - previous as isize + size as isize;
        LIVE.set(live);
        PEAK.set(PEAK.get().max(live));
        LARGEST.set(LARGEST.get().max(size));
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn baseline_replay_without_expanded_table_allocation() {
    let mut decoder = JpegDecoder::new(ZCursor::new(include_bytes!("images/optimized-24x16.jpg").as_slice()));
    COUNTING.set(true);
    decoder.decode_headers().unwrap();
    let pixels = decoder.decode().unwrap();
    assert_eq!(decoder.decode().unwrap(), pixels);
    COUNTING.set(false);
    // Even one bank contains eight 512-entry i32 lookup arrays.
    assert!(LARGEST.get() < 8 * 512 * 4, "largest allocation: {}", LARGEST.get());
}

fn constant_image(width: u16, height: u16, ids: &[u8]) -> Vec<u8> {
    let count = u8::try_from(ids.len()).unwrap();
    let mut image = vec![255, 216, 255, 219, 0, 67, 0];
    image.extend_from_slice(&[1; 64]);
    image.extend_from_slice(&[255, 194, 0, 8 + 3 * count, 8]);
    image.extend_from_slice(&height.to_be_bytes());
    image.extend_from_slice(&width.to_be_bytes());
    image.push(count);
    for &id in ids {
        image.extend_from_slice(&[id, 0x11, 0]);
    }
    image.extend_from_slice(&[255, 196, 0, 20, 0, 1]);
    image.extend_from_slice(&[0; 16]);
    let bits = usize::from(width).div_ceil(8) * usize::from(height).div_ceil(8) * ids.len();
    for approximation in [1, 0x10] {
        image.extend_from_slice(&[255, 218, 0, 6 + 2 * count, count]);
        for &id in ids {
            image.extend_from_slice(&[id, 0]);
        }
        image.extend_from_slice(&[0, 0, approximation]);
        image.resize(image.len() + bits.div_ceil(8), 0);
        if bits % 8 != 0 {
            *image.last_mut().unwrap() = (1 << (8 - bits % 8)) - 1;
        }
    }
    image.extend_from_slice(&[255, 217]);
    image
}

fn measure(width: u16, height: u16, read: bool) {
    let bytes = constant_image(width, height, b"RGB");
    let options = DecoderOptions::default()
        .set_max_width(width.into())
        .set_max_height(height.into());
    let stride = usize::from(width) * 3;
    let mut rows = vec![0; stride * 2];
    LIVE.set(0);
    PEAK.set(0);
    COUNTING.set(true);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes.as_slice()), options);
    let mut session = decoder.scanline_output_complete();
    assert_eq!(session.start().unwrap(), ScanlineStatus::Ready);
    let workspace = session.workspace_bytes().unwrap();
    assert!(workspace < 8 * 1024 * 1024);
    if read {
        assert_eq!(session.output_row_bytes(), Some(stride));
        while session.output_scanline() < usize::from(height) {
            let ScanlineReadStatus::RowsProcessed { rows: count } =
                session.read_scanlines(&mut rows, stride).unwrap()
            else {
                panic!("incomplete strip")
            };
            assert!(count > 0 && rows[..count * stride].iter().all(|&b| b == 128));
        }
        assert_eq!(session.finish().unwrap(), ScanlineStatus::Complete);
    }
    COUNTING.set(false);
    let heap = usize::try_from(PEAK.get()).unwrap();
    println!("{width}x{height}: {workspace} bytes workspace, {heap} bytes peak decoder heap");
    assert!(heap <= workspace);
}

#[test]
#[ignore = "large memory measurement"]
fn image_36mp() {
    measure(6000, 6000, true);
}

#[test]
#[ignore = "large memory measurement"]
fn image_94mp() {
    measure(9700, 9700, true);
}

#[test]
fn preflight_558mp() {
    measure(19866, 28087, false);
}

#[test]
#[ignore = "large memory measurement"]
fn image_558mp() {
    measure(19866, 28087, true);
}

#[test]
fn two_band_progressive_output() {
    use core::num::NonZeroU32;
    use zune_core::colorspace::ColorSpace;
    use zune_jpeg::JpegScale;
    let data = constant_image(19, 13, &[1, 2]);
    for scale in [
        JpegScale::Full,
        JpegScale::Half,
        JpegScale::Quarter,
        JpegScale::Eighth,
        JpegScale::ThreeEighths,
        JpegScale::FiveEighths,
        JpegScale::ThreeQuarters,
        JpegScale::SevenEighths,
    ] {
        let options = DecoderOptions::default()
            .jpeg_set_scale(scale)
            .jpeg_set_out_colorspace(ColorSpace::MultiBand(NonZeroU32::new(2).unwrap()));
        let mut reference = JpegDecoder::new_with_options(ZCursor::new(&data), options);
        let expected = reference.decode().unwrap();
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&data), options);
        let mut session = decoder.scanline_output_complete();
        session.start().unwrap();
        let stride = session.output_row_bytes().unwrap();
        let mut row = vec![0; stride];
        for expected in expected.chunks_exact(stride) {
            assert_eq!(
                session.read_scanlines(&mut row, stride).unwrap(),
                ScanlineReadStatus::RowsProcessed { rows: 1 }
            );
            assert_eq!(row, expected);
        }
        assert_eq!(session.finish().unwrap(), ScanlineStatus::Complete);
    }
}

fn constant_sequential_multi_sos(width: u16, height: u16, ids: &[u8]) -> Vec<u8> {
    let count = u8::try_from(ids.len()).unwrap();
    let mut image = vec![255, 216, 255, 219, 0, 67, 0];
    image.extend_from_slice(&[1; 64]);
    image.extend_from_slice(&[255, 192, 0, 8 + 3 * count, 8]);
    image.extend_from_slice(&height.to_be_bytes());
    image.extend_from_slice(&width.to_be_bytes());
    image.push(count);
    for &id in ids {
        image.extend_from_slice(&[id, 0x11, 0]);
    }
    // DC table 0: 1-bit `0` -> symbol 0; AC table 0: 1-bit `0` -> EOB (0x00).
    for class_id in [0x00u8, 0x10] {
        image.extend_from_slice(&[255, 196, 0, 20, class_id, 1]);
        image.extend_from_slice(&[0; 16]);
    }
    let bits = usize::from(width).div_ceil(8) * usize::from(height).div_ceil(8) * 2;
    for &id in ids {
        image.extend_from_slice(&[255, 218, 0, 8, 1, id, 0, 0, 63, 0]);
        image.resize(image.len() + bits.div_ceil(8), 0);
        if bits % 8 != 0 {
            *image.last_mut().unwrap() = (1 << (8 - bits % 8)) - 1;
        }
    }
    image.extend_from_slice(&[255, 217]);
    image
}

#[test]
fn absent_eoi_progressive_and_sequential_multi_sos_stay_strip_bounded() {
    use zune_jpeg::JpegScale;
    let sources = [
        ("progressive", constant_image(6000, 6000, b"RGB")),
        ("sequential_multi_sos", constant_sequential_multi_sos(6000, 6000, b"RGB")),
    ];
    for (name, full_source) in &sources {
        let no_eoi = &full_source[..full_source.len() - 2];
        for scale in [JpegScale::Full, JpegScale::Eighth] {
            let options = DecoderOptions::default()
                .set_max_width(6000)
                .set_max_height(6000)
                .jpeg_set_scale(scale);
            let out_w = (6000 * scale.numerator()).div_ceil(scale.denominator());
            let out_h = (6000 * scale.numerator()).div_ceil(scale.denominator());
            let stride = out_w * 3;
            let mut rows = vec![0u8; stride * 16];
            let mut packed = if scale != JpegScale::Full {
                let mut reference =
                    JpegDecoder::new_with_options(ZCursor::new(no_eoi), options);
                reference.decode_headers().unwrap();
                let mut buf = vec![0; reference.scaled_output_buffer_size(scale).unwrap()];
                reference.decode_scaled_into(scale, &mut buf).unwrap();
                Some(buf)
            } else {
                None
            };
            LIVE.set(0);
            PEAK.set(0);
            COUNTING.set(true);
            let mut decoder = JpegDecoder::new_with_options(ZCursor::new(no_eoi), options);
            let mut session = decoder.scanline_output_complete();
            assert_eq!(session.start().unwrap(), ScanlineStatus::Ready);
            let workspace = session.workspace_bytes().unwrap();
            assert!(
                workspace < 8 * 1024 * 1024,
                "{name} {scale:?}: workspace {workspace} fell back to full-frame planes"
            );
            assert_eq!(session.output_row_bytes(), Some(stride));
            let mut y = 0;
            while y < out_h {
                let ScanlineReadStatus::RowsProcessed { rows: count } =
                    session.read_scanlines(&mut rows, stride).unwrap()
                else {
                    panic!("{name} {scale:?}: incomplete strip at row {y}");
                };
                assert!(count > 0);
                if let Some(expected) = packed.as_deref() {
                    assert_eq!(
                        &rows[..count * stride],
                        &expected[y * stride..(y + count) * stride],
                        "{name} {scale:?}: mismatch at row {y}"
                    );
                } else {
                    assert!(
                        rows[..count * stride].iter().all(|&b| b == 128),
                        "{name} {scale:?}: unexpected pixel at row {y}"
                    );
                }
                y += count;
            }
            assert_eq!(session.finish().unwrap(), ScanlineStatus::Complete);
            COUNTING.set(false);
            let peak = usize::try_from(PEAK.get()).unwrap();
            println!("6000x6000 no-EOI {name} {scale:?}: {workspace} bytes workspace, {peak} bytes peak");
            assert!(
                peak <= workspace,
                "{name} {scale:?}: peak {peak} > workspace {workspace}"
            );
            drop(packed.take());
        }
    }
    // Verify packed parity directly at Full, Half, and Eighth on smaller no-EOI images.
    for full_source in [
        constant_image(64, 64, b"RGB"),
        constant_sequential_multi_sos(64, 64, b"RGB"),
    ] {
        let no_eoi = &full_source[..full_source.len() - 2];
        for scale in [JpegScale::Full, JpegScale::Half, JpegScale::Eighth] {
            let options = DecoderOptions::default().jpeg_set_scale(scale);
            let expected = JpegDecoder::new_with_options(ZCursor::new(no_eoi), options)
                .decode()
                .unwrap();
            let mut decoder = JpegDecoder::new_with_options(ZCursor::new(no_eoi), options);
            let mut session = decoder.scanline_output_complete();
            assert_eq!(session.start().unwrap(), ScanlineStatus::Ready);
            let stride = session.output_row_bytes().unwrap();
            let mut out = vec![0; expected.len()];
            let mut offset = 0;
            while offset < out.len() {
                let ScanlineReadStatus::RowsProcessed { rows } =
                    session.read_scanlines(&mut out[offset..], stride).unwrap()
                else {
                    panic!("incomplete strip");
                };
                offset += rows * stride;
            }
            assert_eq!(session.finish().unwrap(), ScanlineStatus::Complete);
            assert_eq!(out, expected);
        }
    }
}

#[test]
fn wide_sampled_sequential_grayscale_respects_workspace() {
    let bytes = constant_sequential_grayscale(16_384, 8, 0x14);
    let options = DecoderOptions::default()
        .set_max_width(16_384)
        .set_max_height(8);
    let expected = JpegDecoder::new_with_options(ZCursor::new(bytes.as_slice()), options)
        .decode()
        .unwrap();
    let stride = 16_384 * 3;
    let mut out = vec![0u8; stride * 8];
    LIVE.set(0);
    PEAK.set(0);
    COUNTING.set(true);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes.as_slice()), options);
    let mut session = decoder.scanline_output_complete();
    assert_eq!(session.start().unwrap(), ScanlineStatus::Ready);
    let workspace = session.workspace_bytes().unwrap();
    let mut offset = 0;
    while offset < out.len() {
        let ScanlineReadStatus::RowsProcessed { rows } =
            session.read_scanlines(&mut out[offset..], stride).unwrap()
        else {
            panic!("incomplete strip");
        };
        offset += rows * stride;
    }
    assert_eq!(session.finish().unwrap(), ScanlineStatus::Complete);
    COUNTING.set(false);
    let peak = usize::try_from(PEAK.get()).unwrap();
    println!("16384x8 1x4 grayscale: {workspace} bytes workspace, {peak} bytes peak");
    assert!(
        peak <= workspace,
        "16384x8 1x4 grayscale: peak {peak} > workspace {workspace}"
    );
    assert_eq!(out, expected);
}

#[test]
fn strict_truncated_preflight_avoids_coefficient_planes() {
    let source = constant_image(1024, 1024, b"RGB");
    let options = DecoderOptions::default().set_strict_mode(true);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&source[..source.len() - 3]), options);
    LARGEST.set(0);
    COUNTING.set(true);
    let error = decoder.scanline_output_complete().start().unwrap_err();
    COUNTING.set(false);
    assert!(error.is_recoverable_eof());
    assert!(LARGEST.get() < 1024 * 1024 * std::mem::size_of::<i16>());
}

#[test]
fn suspended_progressive_replay_respects_workspace() {
    let source = constant_image(1024, 1024, b"RGB");
    let mut pixels = vec![0; 1024 * 1024 * 3];
    LIVE.set(0);
    COUNTING.set(true);
    let mut decoder = JpegDecoder::new(ZCursor::new(&source[..source.len() - 3]));
    decoder.set_incremental_mode(true);
    assert!(decoder.decode_into(&mut pixels).unwrap_err().is_recoverable_eof());
    let retained = LIVE.get();
    let mut session = decoder.scanline_output_complete();
    assert_eq!(session.start().unwrap(), ScanlineStatus::Ready);
    PEAK.set(LIVE.get());
    let workspace = session.workspace_bytes().unwrap();
    assert_eq!(session.finish().unwrap(), ScanlineStatus::Complete);
    COUNTING.set(false);
    assert!(retained as usize > workspace);
    assert!(PEAK.get() as usize <= workspace);
}

#[test]
fn fractional_scaled_workspace() {
    use zune_jpeg::JpegScale::*;
    let data = include_bytes!("images/progressive-fractional-17x121.jpg");
    for scale in [Eighth, Quarter, ThreeEighths, Half, FiveEighths, ThreeQuarters, SevenEighths] {
        let options = DecoderOptions::default().jpeg_set_scale(scale);
        LIVE.set(0);
        PEAK.set(0);
        COUNTING.set(true);
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
        let mut session = decoder.scanline_output_complete();
        session.start().unwrap();
        let workspace = session.workspace_bytes().unwrap();
        assert_eq!(session.finish().unwrap(), ScanlineStatus::Complete);
        COUNTING.set(false);
        assert!(PEAK.get() as usize <= workspace, "{scale:?}");
    }
}

#[test]
fn indexed_trailer_metadata_has_no_allocation_cost_when_skipped() {
    use zune_jpeg::JpegScale;

    for restarts in [false, true] {
        let (image, trailer) = grayscale::with_trailer(restarts, true);
        let plain = [&image[..trailer], &[0xff, 0xd9]].concat();
        for lazy in [false, true] {
            let allocation = |source: &[u8]| {
                let mut decoder = JpegDecoder::new(ZCursor::new(source));
                decoder.decode_headers().unwrap();
                decoder.set_skip_indexed_trailer_metadata(true);
                // Enable the counter only after parsing the pre-scan EXIF.
                ALLOCATED.set(0);
                COUNTING.set(true);
                let mut pixels = [0; 8 * 8 * 3];
                if lazy {
                    let mut index = decoder.into_lazy_indexed().unwrap().unwrap();
                    index
                        .decode_region_into(JpegScale::Full, 0..8, 0..8, &mut pixels)
                        .unwrap();
                } else {
                    let mut index = decoder.into_indexed().unwrap().unwrap();
                    index
                        .decode_region_into(JpegScale::Full, 0..8, 0..8, &mut pixels)
                        .unwrap();
                }
                COUNTING.set(false);
                ALLOCATED.get()
            };
            assert_eq!(
                allocation(&image),
                allocation(&plain),
                "restarts={restarts}, lazy={lazy}"
            );
        }
    }
}

const LARGE_DHT_BODY_LEN: usize = 65_511;

fn with_trailing_dht(source: &[u8]) -> Vec<u8> {
    // Twelve 4-bit codes for DC categories 11 down to 0.
    let mut table = [0; 29];
    table[4] = 12;
    table[17..].copy_from_slice(&[11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]);
    let mut image = source[..source.len() - 2].to_vec();
    for count in [1, LARGE_DHT_BODY_LEN / table.len()] {
        image.extend([0xff, 0xc4]);
        image.extend(
            u16::try_from(2 + count * table.len())
                .unwrap()
                .to_be_bytes(),
        );
        for _ in 0..count {
            image.extend(table);
        }
    }
    image.extend([0xff, 0xd9]);
    image
}

#[test]
fn indexed_readers_release_marker_allocations() {
    use zune_jpeg::JpegScale;

    for (dri, plain) in [
        (
            false,
            include_bytes!("images/region-444_65x67.jpg").as_slice(),
        ),
        (
            true,
            include_bytes!("images/region-gray-dri7.jpg").as_slice(),
        ),
    ] {
        let expected = JpegDecoder::new(ZCursor::new(plain)).decode().unwrap();
        let trailer = with_trailing_dht(plain);
        let mut header = vec![0xff, 0xd8, 0xff, 0xe0, 0xff, 0xff];
        header.resize(header.len() + usize::from(u16::MAX) - 2, 0);
        header.extend_from_slice(&plain[2..]);
        // A previous sequential decode can leave an expanded first-SOS snapshot at conversion.
        for (lazy, replay) in [(false, false), (true, false), (true, true)] {
            let retained = |source: &[u8]| {
                LIVE.set(0);
                COUNTING.set(true);
                let mut decoder = JpegDecoder::new(ZCursor::new(source));
                if replay {
                    assert_eq!(decoder.decode().unwrap(), expected);
                }
                macro_rules! measure {
                    ($reader:expr) => {{
                        let mut reader = $reader.unwrap().unwrap();
                        let built = LIVE.get();
                        let scale = JpegScale::Full;
                        let (w, h) = reader.dimensions(scale);
                        let mut pixel = [0; 3];
                        reader
                            .decode_region_into(scale, w - 1..w, h - 1..h, &mut pixel)
                            .unwrap();
                        assert_eq!(pixel, expected[expected.len() - 3..]);
                        let complete = LIVE.get();
                        reader
                            .decode_region_into(scale, 0..1, 0..1, &mut pixel)
                            .unwrap();
                        assert_eq!(pixel, expected[..3]);
                        [built, complete]
                    }};
                }
                let heap = if lazy {
                    measure!(decoder.into_lazy_indexed())
                } else {
                    measure!(decoder.into_indexed())
                };
                COUNTING.set(false);
                heap
            };
            let baseline = retained(plain);
            let dht = retained(&trailer);
            let app = retained(&header);
            println!("DRI={dri}, lazy={lazy}, replay={replay}, plain={baseline:?}, trailing DHT={dht:?}, pre-scan APP={app:?}");
            assert_eq!(dht, baseline);
            assert_eq!(app, baseline);
        }
    }
}

#[test]
fn cancelled_indexed_dht_releases_marker_allocations() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use zune_jpeg::errors::DecodeErrors;
    use zune_jpeg::JpegScale;

    let plain = include_bytes!("images/region-444_65x67.jpg").as_slice();
    let expected = JpegDecoder::new(ZCursor::new(plain)).decode().unwrap();
    let trailer = with_trailing_dht(plain);
    LIVE.set(0);
    LARGEST.set(0);
    COUNTING.set(true);
    let mut decoder = JpegDecoder::new(ZCursor::new(&trailer));
    let armed = AtomicBool::new(true);
    // The short DHT has committed by the first poll while reading the large DHT body.
    decoder.set_cancel(move || {
        LARGEST.get() >= LARGE_DHT_BODY_LEN && armed.swap(false, Ordering::Relaxed)
    });
    let mut reader = decoder.into_lazy_indexed().unwrap().unwrap();
    let base = LIVE.get();
    assert_eq!(reader.checkpoint_bytes(), 0);
    let scale = JpegScale::Full;
    let (w, h) = reader.dimensions(scale);
    let mut pixel = [0; 3];
    assert!(matches!(
        reader.decode_region_into(scale, w - 1..w, h - 1..h, &mut pixel),
        Err(DecodeErrors::Cancelled)
    ));
    assert_eq!(reader.eoi_offset(), None);
    let cancelled = LIVE.get();
    let after_checkpoints = base + reader.checkpoint_bytes() as isize;
    reader
        .decode_region_into(scale, w - 1..w, h - 1..h, &mut pixel)
        .unwrap();
    assert_eq!(pixel, expected[expected.len() - 3..]);
    assert_eq!(reader.eoi_offset(), Some(trailer.len()));
    let retried = LIVE.get();
    reader
        .decode_region_into(scale, 0..1, 0..1, &mut pixel)
        .unwrap();
    assert_eq!(pixel, expected[..3]);
    COUNTING.set(false);
    println!("base with checkpoints={after_checkpoints}, cancelled={cancelled}, retried={retried}");
    assert_eq!(cancelled, after_checkpoints);
    assert_eq!(retried, after_checkpoints);
}

#[test]
fn progressive_retention_matches_live_allocations() {
    use zune_jpeg::JpegScale;
    let mut image =
        include_bytes!("../../../test-images/jpeg/progressive_restart_420.jpg").to_vec();
    let gain = b"urn:iso:std:iso:ts:21496:-1\0payload";
    image.splice(
        2..2,
        [255, 226, 0, (gain.len() + 2) as u8]
            .into_iter()
            .chain(gain.iter().copied()),
    );
    let data = image.as_slice();
    for scale in [JpegScale::Full, JpegScale::Half] {
        let opts = DecoderOptions::default().jpeg_set_scale(scale);
        let open = |budget| {
            let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), opts);
            decoder.decode().unwrap();
            let metadata = decoder.metadata_bytes();
            (decoder.into_progressive_index(budget).unwrap().unwrap(), metadata)
        };
        let without_checkpoints = open(0).0.workspace_bytes().unwrap();
        let mut row = [0; 256 * 3];
        LIVE.set(0);
        PEAK.set(0);
        COUNTING.set(true);
        let (mut index, metadata) = open(65536);
        let base = index.retained_bytes();
        let bound = index.workspace_bytes().unwrap();
        assert_eq!(base, LIVE.get() as usize);
        let stride = index.output_row_bytes();
        index
            .read_rows(index.dimensions().1 - 1, &mut row[..stride])
            .unwrap();
        assert_eq!(index.retained_bytes(), LIVE.get() as usize);
        assert!(index.checkpoint_bytes() > 0);
        assert_eq!(bound, without_checkpoints + index.checkpoint_bytes());
        assert!(index.retained_bytes() - metadata <= bound);
        index.release_workspace();
        assert_eq!(index.retained_bytes(), LIVE.get() as usize);
        assert_eq!(index.retained_bytes(), base + index.checkpoint_bytes());
        drop(index);
        COUNTING.set(false);
        assert_eq!(LIVE.get(), 0);
    }
}
