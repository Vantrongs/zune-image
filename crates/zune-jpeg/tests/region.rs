//! Region fixtures use the RGB frame digests from the sequential decoder at 3274301c.
#[path = "common/grayscale.rs"]
mod grayscale;

use core::ops::Range;

use zune_core::bytestream::ZCursor;
use zune_jpeg::{IndexedJpeg, JpegDecoder, JpegScale};
const SCALES: [JpegScale; 4] = [
    JpegScale::Full,
    JpegScale::Half,
    JpegScale::Quarter,
    JpegScale::Eighth,
];
const CASES: &[(&str, &[u8], [u64; 4])] = &[
    (
        "region-420",
        include_bytes!("images/region-420.jpg"),
        [
            0xfc4df2d02cfc1c8c,
            0x6627a023afa806c5,
            0x7c991ff84a516173,
            0x6c241bd3b8ed4ba3,
        ],
    ),
    (
        "region-422_65x67",
        include_bytes!("images/region-422_65x67.jpg"),
        [
            0xea175f19f718b7a,
            0xe520c7317864ac6e,
            0x2df7e3dcebe7a351,
            0x25c695e4f7715cae,
        ],
    ),
    (
        "region-440_65x65",
        include_bytes!("images/region-440_65x65.jpg"),
        [
            0x18e0e343355d3e38,
            0x689e628a6e7e0330,
            0x6542f8e4c20ec0ce,
            0xa6205e15d3cb5d12,
        ],
    ),
    (
        "region-444_65x67",
        include_bytes!("images/region-444_65x67.jpg"),
        [
            0x80fb53db8026e954,
            0x34a392cc71af0a2d,
            0x48cfeb61b690fbc4,
            0xcae7def73e348e04,
        ],
    ),
    (
        "region-cmyk",
        include_bytes!("images/region-cmyk.jpg"),
        [
            0x7a592114d6f57a5d,
            0x65b07efb1a5f54e3,
            0x6138fd246368f4c6,
            0x25324f73e3cb1c94,
        ],
    ),
    (
        "region-gray-dri7",
        include_bytes!("images/region-gray-dri7.jpg"),
        [
            0x280fe7c39b39ba56,
            0xb4afb1f4b136b27b,
            0x54e05895d8ff1964,
            0x16265c5896bfc107,
        ],
    ),
    (
        "region-ycck",
        include_bytes!("images/region-ycck.jpg"),
        [
            0xda8b97239dc3983a,
            0x6d6891851a94f145,
            0xff18443e72a9c654,
            0xeb25234204959faf,
        ],
    ),
    (
        "fancy_narrow_420_4x67",
        include_bytes!("../../../test-images/jpeg/fancy_narrow_420_4x67.jpg"),
        [
            0x9c0c9e0fa9187aae,
            0xb5caf1d81dd7496a,
            0x2597aeda066d77a5,
            0xb12e8211e59221d2,
        ],
    ),
];
fn compare(
    index: &mut IndexedJpeg<ZCursor<&[u8]>>, frame: &[u8], scale: JpegScale, x: Range<usize>,
    y: Range<usize>,
) -> usize {
    let (w, _) = index.dimensions(scale);
    let len = x.len() * y.len() * 3;
    let mut crop = vec![0x5a; len + 5];
    let visited = index
        .decode_region_into(scale, x.clone(), y.clone(), &mut crop)
        .unwrap();
    assert_eq!(&crop[len..], &[0x5a; 5]);
    for (row, pixels) in y.clone().zip(crop[..len].chunks_exact(x.len() * 3)) {
        let start = (row * w + x.start) * 3;
        assert_eq!(
            pixels,
            &frame[start..start + pixels.len()],
            "{scale:?} {x:?} {y:?} row {row}"
        );
    }
    visited
}

#[test]
fn irregular_crops_and_vertical_strips_match_frozen_sequential_frames() {
    for &(name, source, hashes) in CASES {
        let mut reference = JpegDecoder::new(ZCursor::new(source));
        reference.decode_headers().unwrap();
        let mut index = JpegDecoder::new(ZCursor::new(source))
            .into_indexed()
            .unwrap()
            .unwrap();
        for (scale, hash) in SCALES.into_iter().zip(hashes) {
            let (w, h) = index.dimensions(scale);
            let mut frame = vec![0; w * h * 3];
            reference.decode_scaled_into(scale, &mut frame).unwrap();
            let actual = frame.iter().fold(0xcbf29ce484222325u64, |h, &v| {
                (h ^ u64::from(v)).wrapping_mul(0x100000001b3)
            });
            assert_eq!(actual, hash, "{name} {scale:?}");
            for x in [w - 1, w / 2, 0] {
                for y in [h - 1, h / 2, 0] {
                    compare(&mut index, &frame, scale, x..x + 1, y..y + 1);
                }
            }
            // Off-grid boundaries on both axes, including single-pixel crops.
            for i in 1..=23 {
                let x = (i * 313) % w;
                let y = (i * 227) % h;
                compare(
                    &mut index,
                    &frame,
                    scale,
                    x..(x + i % 19 + 1).min(w),
                    y..(y + i % 25 + 1).min(h),
                );
            }
            let strips = w.min(13);
            for i in (0..strips).rev() {
                compare(
                    &mut index,
                    &frame,
                    scale,
                    i * w / strips..(i + 1) * w / strips,
                    0..h,
                );
            }
        }
    }
}

#[test]
fn coded_regions_bound_prefix_work_and_clip_the_final_mcu() {
    for &(name, source, _) in CASES {
        if name != "region-gray-dri7" && name != "region-420" {
            continue;
        }
        let mut index = JpegDecoder::new(ZCursor::new(source))
            .into_indexed()
            .unwrap()
            .unwrap();
        let (nx, ny) = index.mcu_dimensions();
        let gray = name == "region-gray-dri7";
        if gray {
            assert_eq!(index.index_bytes(), (nx * ny).div_ceil(7) * 4);
        }
        let mut reference = JpegDecoder::new(ZCursor::new(source));
        reference.decode_headers().unwrap();
        for scale in SCALES {
            let (w, h) = index.dimensions(scale);
            let side = if gray { 8 } else { 16 } / scale.denominator();
            assert_eq!(index.mcu_size(scale), (side, side));
            let x = (nx - 1) * side;
            let y = (ny - 1) * side;
            let mut crop = vec![0; (w - x) * (h - y) * 3];
            let work = index
                .decode_mcu_region_into(scale, nx - 1..nx, ny - 1..ny, &mut crop)
                .unwrap();
            if gray {
                assert_eq!(work, (nx * ny - 1) % 7 + 1);
            } else {
                assert!(work <= 2 * (31 + 2), "{scale:?}: {work}");
            }
            assert!(work < nx * ny / 8);
            let mut frame = vec![0; w * h * 3];
            reference.decode_scaled_into(scale, &mut frame).unwrap();
            for (row, bytes) in (y..h).zip(crop.chunks_exact((w - x) * 3)) {
                assert_eq!(bytes, &frame[(row * w + x) * 3..(row + 1) * w * 3]);
            }
        }
    }
}

#[test]
fn skipped_entropy_and_restart_markers_are_validated_up_front() {
    let source = include_bytes!("images/region-gray-dri7.jpg");
    let markers: Vec<_> = source
        .windows(2)
        .enumerate()
        .filter(|(_, pair)| pair[0] == 255 && (0xd0..=0xd7).contains(&pair[1]))
        .map(|(i, _)| i)
        .collect();
    for &marker in &[
        markers[0],
        markers[markers.len() / 2],
        *markers.last().unwrap(),
    ] {
        let mut truncated = source.to_vec();
        truncated.drain(marker - 3..marker);
        assert!(JpegDecoder::new(ZCursor::new(truncated))
            .into_indexed()
            .is_err());
        let mut wrong_restart = source.to_vec();
        wrong_restart[marker + 1] ^= 1;
        assert!(JpegDecoder::new(ZCursor::new(wrong_restart))
            .into_indexed()
            .is_err());
    }
    let source = include_bytes!("images/region-420.jpg");
    let sos = source.windows(2).position(|p| p == [255, 218]).unwrap();
    let data = sos + 2 + usize::from(u16::from_be_bytes([source[sos + 2], source[sos + 3]]));
    for position in [data + 5, source.len() / 2, source.len() - 5] {
        let mut broken = source.to_vec();
        broken[position..position + 2].copy_from_slice(&[255, 217]);
        assert!(JpegDecoder::new(ZCursor::new(broken))
            .into_indexed()
            .is_err());
    }
    assert!(JpegDecoder::new(ZCursor::new(&source[..source.len() - 2]))
        .into_indexed()
        .is_err());
}

#[test]
fn unsupported_scans_and_invalid_regions_are_explicit() {
    for source in [
        include_bytes!("images/progressive-ycck.jpg").as_slice(),
        include_bytes!("../../../test-images/jpeg/non_interleaved_420_64x64.jpg").as_slice(),
    ] {
        assert!(JpegDecoder::new(ZCursor::new(source))
            .into_indexed()
            .unwrap()
            .is_none());
    }
    let source = include_bytes!("images/region-440_65x65.jpg");
    let mut index = JpegDecoder::new(ZCursor::new(source))
        .into_indexed()
        .unwrap()
        .unwrap();
    let mut out = [91; 2];
    for (x, y) in [
        (0..0, 0..1),
        (usize::MAX - 1..usize::MAX, 0..1),
        (0..1, 0..1),
    ] {
        assert!(index
            .decode_region_into(JpegScale::Full, x, y, &mut out)
            .is_err());
    }
    assert_eq!(out, [91; 2]);
}

#[test]
fn unsupported_preflight_preserves_sequential_output_and_options() {
    use zune_core::colorspace::ColorSpace;
    use zune_core::options::DecoderOptions;

    for (source, format) in [
        (
            include_bytes!("images/progressive-ycck.jpg").as_slice(),
            ColorSpace::RGB,
        ),
        (
            include_bytes!("../../../test-images/jpeg/non_interleaved_420_64x64.jpg").as_slice(),
            ColorSpace::RGB,
        ),
        (
            include_bytes!("../../../test-images/jpeg/fox410.jpg").as_slice(),
            ColorSpace::RGB,
        ),
        (
            include_bytes!("../../../test-images/jpeg/lumaa_h_sampled_unused_component.jpg")
                .as_slice(),
            ColorSpace::Luma,
        ),
    ] {
        let options = DecoderOptions::default()
            .set_strict_mode(false)
            .jpeg_set_out_colorspace(format);
        let make = || JpegDecoder::new_with_options(ZCursor::new(source), options);
        let scale = JpegScale::Half;
        let mut reference = make();
        reference.decode_headers().unwrap();
        let size = reference.scaled_output_buffer_size(scale).unwrap();
        let mut expected = vec![0; size];
        reference.decode_scaled_into(scale, &mut expected).unwrap();

        let mut decoder = make();
        assert!(!decoder.can_index().unwrap());
        assert!(!decoder.options().strict_mode());
        let mut actual = vec![0x5a; size];
        decoder.decode_scaled_into(scale, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert!(decoder.into_indexed().unwrap().is_none());
    }
}

#[test]
fn checking_eligibility_between_scanlines_preserves_progress() {
    use zune_jpeg::{ScanlineReadStatus, ScanlineStatus};

    for (source, supported) in [
        (
            include_bytes!("images/region-422_65x67.jpg").as_slice(),
            true,
        ),
        (
            include_bytes!("../../../test-images/jpeg/non_interleaved_420_64x64.jpg").as_slice(),
            false,
        ),
    ] {
        let expected = JpegDecoder::new(ZCursor::new(source)).decode().unwrap();
        let mut decoder = JpegDecoder::new(ZCursor::new(source));
        let mut scanlines = decoder.scanline_output();
        assert_eq!(scanlines.start().unwrap(), ScanlineStatus::Ready);
        let stride = scanlines.output_row_bytes().unwrap();
        let mut row = vec![0; stride];
        assert_eq!(
            scanlines.read_scanlines(&mut row, stride).unwrap(),
            ScanlineReadStatus::RowsProcessed { rows: 1 }
        );
        drop(scanlines);
        assert_eq!(decoder.can_index().unwrap(), supported);
        let mut scanlines = decoder.scanline_output();
        assert_eq!(scanlines.output_scanline(), 1);
        assert_eq!(
            scanlines.read_scanlines(&mut row, stride).unwrap(),
            ScanlineReadStatus::RowsProcessed { rows: 1 }
        );
        assert_eq!(row, expected[stride..2 * stride]);
    }
}

#[test]
fn preflight_validates_the_first_sos_and_tables_without_entropy() {
    use zune_core::options::DecoderOptions;
    use zune_jpeg::errors::DecodeErrors;

    let source = include_bytes!("images/region-gray-dri7.jpg");
    let sos = source.windows(2).position(|p| p == [255, 218]).unwrap();
    let data = sos + 2 + usize::from(u16::from_be_bytes([source[sos + 2], source[sos + 3]]));
    let mut headers = source[..data].to_vec();
    let mut decoder = JpegDecoder::new(ZCursor::new(&headers));
    assert!(decoder.can_index().unwrap());
    assert!(decoder.into_indexed().is_err());

    headers[data - 2] = 62;
    for cached in [false, true] {
        let options = DecoderOptions::default().set_strict_mode(false);
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&headers), options);
        if cached {
            decoder.decode_headers().unwrap();
        }
        assert!(matches!(
            decoder.can_index(),
            Err(DecodeErrors::SosError(_))
        ));
        assert!(!decoder.options().strict_mode());
    }
    headers[data - 2] = 63;
    let limit = DecoderOptions::default().jpeg_set_max_scans(0);
    assert!(JpegDecoder::new_with_options(ZCursor::new(&headers), limit)
        .can_index()
        .is_err());
    let sof = headers.windows(2).position(|p| p == [255, 192]).unwrap();
    headers[sof + 12] = 3;
    assert!(matches!(
        JpegDecoder::new(ZCursor::new(&headers)).can_index(),
        Err(DecodeErrors::DqtError(_))
    ));
    headers[sof + 12] = source[sof + 12];
    headers[sos + 6] = 0x33;
    assert!(JpegDecoder::new(ZCursor::new(&headers))
        .can_index()
        .is_err());
    headers[0] = 0;
    assert!(matches!(
        JpegDecoder::new(ZCursor::new(&headers)).can_index(),
        Err(DecodeErrors::IllegalMagicBytes(_))
    ));
}

#[test]
fn indexed_metadata_includes_trailer_xmp() {
    let source = include_bytes!("images/region-gray-dri7.jpg");
    let mut image = source[..source.len() - 2].to_vec();
    let namespace = b"http://ns.adobe.com/xap/1.0/\0";
    let xmp = b"<x:xmpmeta/>";
    image.extend([255, 225]);
    image.extend(
        u16::try_from(2 + namespace.len() + xmp.len())
            .unwrap()
            .to_be_bytes(),
    );
    image.extend(namespace);
    image.extend(xmp);
    image.extend([255, 217]);
    let mut decoder = JpegDecoder::new(ZCursor::new(&image));
    decoder.decode_headers().unwrap();
    let before = decoder.metadata_bytes();
    let index = decoder.into_indexed().unwrap().unwrap();
    let mut reference = JpegDecoder::new(ZCursor::new(&image));
    reference.set_skip_indexed_trailer_metadata(true);
    reference.decode().unwrap();
    assert_eq!(reference.xmp().unwrap().as_slice(), xmp);
    assert_eq!(index.metadata_bytes(), before + xmp.len());
    assert_eq!(index.metadata_bytes(), reference.metadata_bytes());
}

#[test]
fn skipped_indexed_trailers_preserve_pixels_metadata_and_extent() {
    for restarts in [false, true] {
        let (mut image, trailer) = grayscale::with_trailer(restarts, false);
        // Table definitions before opaque payloads still use the normal parsers.
        image.splice(
            trailer..trailer,
            [0xff, 0xcc, 0, 4, 0, 0x10, 0xff, 0xdd, 0, 4, 0, 3],
        );
        let extent = image.len();
        image.extend(b"container data");
        let make = || {
            let mut decoder = JpegDecoder::new(ZCursor::new(&image));
            decoder.set_skip_indexed_trailer_metadata(true);
            decoder.decode_headers().unwrap();
            decoder
        };
        let decoder = make();
        let header_bytes = decoder.metadata_bytes();
        assert!(header_bytes >= 32 * 1024 - b"Exif\0\0".len());
        let mut pixels = [0; 8 * 8 * 3];
        let mut eager = decoder.into_indexed().unwrap().unwrap();
        assert_eq!(eager.eoi_offset(), extent);
        eager
            .decode_region_into(JpegScale::Full, 0..8, 0..8, &mut pixels)
            .unwrap();
        assert_eq!(pixels, [128; 8 * 8 * 3]);
        assert_eq!(eager.metadata_bytes(), header_bytes);

        pixels.fill(0);
        let mut lazy = make().into_lazy_indexed().unwrap().unwrap();
        assert_eq!(lazy.eoi_offset(), restarts.then_some(extent));
        lazy.decode_region_into(JpegScale::Full, 0..8, 0..8, &mut pixels)
            .unwrap();
        assert_eq!(pixels, [128; 8 * 8 * 3]);
        assert_eq!(lazy.eoi_offset(), Some(extent));
        assert_eq!(lazy.metadata_bytes(), header_bytes);
    }
}

#[test]
fn skipped_indexed_trailers_reject_incomplete_framing_and_bad_markers() {
    for restarts in [false, true] {
        let (image, trailer) = grayscale::with_trailer(restarts, true);
        let invalid = |source: &[u8]| {
            let make = || {
                let mut decoder = JpegDecoder::new(ZCursor::new(source));
                decoder.set_skip_indexed_trailer_metadata(true);
                decoder
            };
            assert!(make().into_indexed().is_err());
            if restarts {
                assert!(make().into_lazy_indexed().is_err());
            } else {
                let mut lazy = make().into_lazy_indexed().unwrap().unwrap();
                assert!(lazy
                    .decode_region_into(JpegScale::Full, 0..8, 0..8, &mut [0; 8 * 8 * 3])
                    .is_err());
                assert_eq!(lazy.eoi_offset(), None);
            }
        };
        // One complete ICC segment, then a short EXIF payload or a missing EOI.
        invalid(&image[..image.len() - 3]);
        invalid(&image[..image.len() - 2]);
        for suffix in [
            &[0xff, 0xe1, 0][..],               // incomplete length
            &[0xff, 0xfe, 0, 1, 0xff, 0xd9],    // COM length below two
            &[0xff, 0xda],                      // second SOS
            &[0xff, 0xd8],                      // unexpected SOI
            &[0xff, 0xc4, 0, 3, 0, 0xff, 0xd9], // malformed DHT
            &[0xff, 0xdb, 0, 3, 0, 0xff, 0xd9], // malformed DQT
            &[0xff, 0xdd, 0, 3, 0, 0xff, 0xd9], // malformed DRI
            #[cfg(feature = "arith")]
            &[0xff, 0xcc, 0, 3, 0, 0xff, 0xd9], // odd DAC payload
        ] {
            invalid(&[&image[..trailer], &[0xff, 0xfe, 0, 2], suffix].concat());
        }
    }
}

#[test]
fn borrowed_poll_shares_the_mcu_interval_and_cancelled_crop_can_retry() {
    check_borrowed_poll(JpegScale::Half);
    check_borrowed_poll(JpegScale::Eighth);
}

fn check_borrowed_poll(scale: JpegScale) {
    use core::cell::Cell;
    use zune_jpeg::errors::DecodeErrors;

    let source = include_bytes!("images/region-444_65x67.jpg");
    let interval = 8;
    let make = || {
        let mut decoder = JpegDecoder::new(ZCursor::new(source));
        decoder.set_cancel_interval(interval);
        decoder
    };
    let mut reference = make();
    reference.decode_headers().unwrap();
    let mut expected = vec![0; reference.scaled_output_buffer_size(scale).unwrap()];
    reference.decode_scaled_into(scale, &mut expected).unwrap();
    let mut pixels = vec![0; expected.len()];
    let polls = Cell::new(0);
    let cancel_at = Cell::new(2);
    let poll = || {
        polls.set(polls.get() + 1);
        polls.get() == cancel_at.get()
    };
    assert!(matches!(
        make().into_indexed_with_poll(&poll),
        Err(DecodeErrors::Cancelled)
    ));
    polls.set(0);
    assert!(matches!(
        make().into_indexed_with_scaled_output_with_poll(scale, &mut pixels, &poll),
        Err(DecodeErrors::Cancelled)
    ));
    polls.set(0);
    cancel_at.set(0);
    let mut index = make()
        .into_indexed_with_scaled_output_with_poll(scale, &mut pixels, &poll)
        .unwrap()
        .unwrap();
    let (nx, ny) = index.mcu_dimensions();
    assert_eq!(polls.get(), (nx * ny).div_ceil(interval));
    assert_eq!(pixels, expected);

    let (w, h) = index.dimensions(scale);
    pixels.fill(0x5a);
    polls.set(0);
    cancel_at.set(2);
    assert!(matches!(
        index.decode_region_into_with_poll(scale, 0..w, 0..h, &mut pixels, &poll),
        Err(DecodeErrors::Cancelled)
    ));
    polls.set(0);
    cancel_at.set(0);
    let visited = index
        .decode_region_into_with_poll(scale, 0..w, 0..h, &mut pixels, &poll)
        .unwrap();
    assert_eq!(polls.get(), visited.div_ceil(interval));
    assert_eq!(pixels, expected);
}

#[test]
fn packed_formats_and_fractional_scales_match() {
    use zune_core::colorspace::ColorSpace;
    use zune_core::options::DecoderOptions;

    for (source, formats) in [
        (
            include_bytes!("images/region-420.jpg").as_slice(),
            &[
                ColorSpace::Luma,
                ColorSpace::BGR,
                ColorSpace::BGRA,
                ColorSpace::YCbCr,
            ][..],
        ),
        (
            include_bytes!("images/region-ycck.jpg").as_slice(),
            &[ColorSpace::RGBA, ColorSpace::CMYK][..],
        ),
        (
            include_bytes!("images/region-cmyk.jpg").as_slice(),
            &[ColorSpace::RGBA, ColorSpace::CMYK][..],
        ),
    ] {
        for &format in formats {
            let opts = DecoderOptions::default().jpeg_set_out_colorspace(format);
            let mut reference = JpegDecoder::new_with_options(ZCursor::new(source), opts);
            reference.decode_headers().unwrap();
            let mut index = JpegDecoder::new_with_options(ZCursor::new(source), opts)
                .into_indexed()
                .unwrap()
                .unwrap();
            assert_eq!(index.output_colorspace(), format);
            for scale in SCALES.into_iter().chain([
                JpegScale::ThreeEighths,
                JpegScale::FiveEighths,
                JpegScale::ThreeQuarters,
                JpegScale::SevenEighths,
            ]) {
                let (w, h) = index.dimensions(scale);
                let n = format.num_components();
                let mut frame = vec![0; w * h * n];
                reference.decode_scaled_into(scale, &mut frame).unwrap();
                let (x, y) = (w / 3, h / 3);
                let mut crop = vec![0; (w - x) * (h - y) * n];
                index
                    .decode_region_into(scale, x..w, y..h, &mut crop)
                    .unwrap();
                for (row, data) in (y..h).zip(crop.chunks_exact((w - x) * n)) {
                    assert_eq!(
                        data,
                        &frame[(row * w + x) * n..(row + 1) * w * n],
                        "{format:?} {scale:?} {row}"
                    );
                }
            }
        }
    }
}

#[test]
fn valid_trailer_and_cancelled_crop_can_be_replayed() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    use zune_jpeg::errors::DecodeErrors;
    let mut image = include_bytes!("images/region-gray-dri7.jpg").to_vec();
    let end = image.len() - 2;
    image.splice(end..end, [255, 254, 0, 3, b'!', 255, 221, 0, 4, 0, 3]);
    let extent = image.len();
    image.extend_from_slice(b"trailing container data");
    let cancel = Arc::new(AtomicBool::new(true));
    let make = || {
        let cancel = cancel.clone();
        let mut decoder = JpegDecoder::new(ZCursor::new(image.as_slice()));
        decoder.set_cancel(move || cancel.load(Ordering::Relaxed));
        decoder
    };
    assert!(matches!(
        make().into_indexed(),
        Err(DecodeErrors::Cancelled)
    ));
    cancel.store(false, Ordering::Relaxed);
    let mut index = make().into_indexed().unwrap().unwrap();
    assert_eq!(index.eoi_offset(), extent);
    let frame = make().decode().unwrap();
    let (w, h) = index.dimensions(JpegScale::Full);
    cancel.store(true, Ordering::Relaxed);
    assert!(matches!(
        index.decode_region_into(JpegScale::Full, w - 1..w, h - 1..h, &mut [0; 3]),
        Err(DecodeErrors::Cancelled)
    ));
    cancel.store(false, Ordering::Relaxed);
    compare(&mut index, &frame, JpegScale::Full, w - 100..w, h - 21..h);
}

#[cfg(feature = "std")]
#[test]
fn buffered_file_style_seeks_preserve_marker_lookahead() {
    use std::io::{BufReader, Cursor};
    for &source in &[
        include_bytes!("images/region-420.jpg").as_slice(),
        include_bytes!("images/region-gray-dri7.jpg").as_slice(),
    ] {
        let expected = JpegDecoder::new(ZCursor::new(source)).decode().unwrap();
        let mut index = JpegDecoder::new(BufReader::with_capacity(11, Cursor::new(source)))
            .into_indexed()
            .unwrap()
            .unwrap();
        let (w, h) = index.dimensions(JpegScale::Full);
        for x in [w - 3, 0, w / 2] {
            for y in [h - 2, 0, h / 2] {
                let mut crop = [0; 18];
                index
                    .decode_region_into(JpegScale::Full, x..x + 3, y..y + 2, &mut crop)
                    .unwrap();
                for (offset, row) in crop.chunks_exact(9).enumerate() {
                    let start = ((y + offset) * w + x) * 3;
                    assert_eq!(row, &expected[start..start + 9]);
                }
            }
        }
    }
}

#[test]
fn exact_restart_interval_ends_with_eoi() {
    // The first complete restart interval is itself a seven-block grayscale scan.
    let mut image = include_bytes!("images/region-gray-dri7.jpg").to_vec();
    let sof = image.windows(2).position(|p| p == [255, 192]).unwrap();
    image[sof + 5..sof + 9].copy_from_slice(&[0, 8, 0, 56]);
    let first_restart = image.windows(2).position(|p| p == [255, 208]).unwrap();
    image.truncate(first_restart);
    image.extend([255, 217]);
    let index = JpegDecoder::new(ZCursor::new(&image))
        .into_indexed()
        .unwrap()
        .unwrap();
    assert_eq!(index.mcu_dimensions(), (7, 1));
    image.splice(first_restart..first_restart, [255, 208]);
    assert!(JpegDecoder::new(ZCursor::new(&image))
        .into_indexed()
        .is_err());
}

#[test]
fn entropy_stuffing_and_marker_fill_are_distinct() {
    use zune_core::options::DecoderOptions;

    let source = include_bytes!("images/region-gray-dri7.jpg");
    let sos = source.windows(2).position(|p| p == [255, 218]).unwrap();
    let data = sos + 2 + usize::from(u16::from_be_bytes([source[sos + 2], source[sos + 3]]));
    for (code, valid) in [(0, false), (208, true), (217, true)] {
        let marker = data
            + source[data..]
                .windows(2)
                .position(|p| p == [255, code])
                .unwrap();
        let mut image = source.to_vec();
        image.splice(marker..marker, [255, 255]);
        let make = |strict| {
            JpegDecoder::new_with_options(
                ZCursor::new(&image),
                DecoderOptions::default().set_strict_mode(strict),
            )
        };
        assert_eq!(
            make(false).decode().unwrap(),
            JpegDecoder::new(ZCursor::new(source)).decode().unwrap()
        );
        assert_eq!(make(true).decode().is_ok(), valid);
        assert_eq!(make(false).into_indexed().is_ok(), valid);
    }
}

#[test]
fn trailer_metadata_cannot_precede_dnl() {
    let source = include_bytes!("images/region-gray-dri7.jpg");
    for marker in [254, 239] {
        let mut image = source.to_vec();
        let eoi = image.len() - 2;
        image.splice(eoi..eoi, [255, marker, 0, 3, 42, 255, 220, 0, 4, 1, 11]);
        let strict = zune_core::options::DecoderOptions::default().set_strict_mode(true);
        let make = || JpegDecoder::new_with_options(ZCursor::new(&image), strict);
        assert!(make().into_indexed().is_err());
        assert!(make().decode().is_err());
        let mut decoder = make();
        let mut scanlines = decoder.scanline_output_complete();
        assert!(scanlines.start().and_then(|_| scanlines.finish()).is_err());
    }
}

#[test]
fn overview_and_immediate_random_access_match_sequential() {
    for &(name, source, _) in CASES {
        let make = || JpegDecoder::new(ZCursor::new(source));
        let mut reference = make();
        reference.decode_headers().unwrap();
        for scale in SCALES.into_iter().chain([
            JpegScale::ThreeEighths,
            JpegScale::FiveEighths,
            JpegScale::ThreeQuarters,
            JpegScale::SevenEighths,
        ]) {
            let len = reference.scaled_output_buffer_size(scale).unwrap();
            let mut frame = vec![0; len];
            reference.decode_scaled_into(scale, &mut frame).unwrap();
            let mut out = vec![0x5a; len + 1];
            let mut decoder = make();
            assert!(decoder.can_index().unwrap(), "{name}");
            let mut index = decoder
                .into_indexed_with_scaled_output(scale, &mut out)
                .unwrap()
                .unwrap();
            assert_eq!(out[len], 0x5a);
            assert_eq!(&out[..len], frame, "{name} {scale:?}");
            let (w, h) = index.dimensions(scale);
            compare(&mut index, &frame, scale, w / 2..w, h / 3..h);
        }
    }

    let mut out = [91; 2];
    let decoder = JpegDecoder::new(ZCursor::new(CASES[0].1));
    assert!(matches!(
        decoder.into_indexed_with_scaled_output(JpegScale::Full, &mut out),
        Err(zune_jpeg::errors::DecodeErrors::TooSmallOutput(_, 2))
    ));
    let progressive = include_bytes!("images/progressive-ycck.jpg");
    assert!(JpegDecoder::new(ZCursor::new(progressive))
        .into_indexed_with_scaled_output(JpegScale::Full, &mut out)
        .unwrap()
        .is_none());
    assert_eq!(out, [91; 2]);
}

#[test]
fn one_row_crops_can_cancel_inside_prefix_or_visible_mcus_and_retry() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use zune_jpeg::errors::DecodeErrors;

    let mut image = include_bytes!("images/region-420.jpg").to_vec();
    let sos = image.windows(2).position(|p| p == [255, 218]).unwrap();
    image.splice(sos..sos, [255, 221, 0, 4, 255, 255]);
    let scale = JpegScale::Eighth;
    let mut reference = JpegDecoder::new(ZCursor::new(&image));
    reference.decode_headers().unwrap();
    let mut frame = vec![0; reference.scaled_output_buffer_size(scale).unwrap()];
    reference.decode_scaled_into(scale, &mut frame).unwrap();
    let polls = Arc::new(AtomicUsize::new(2));
    let observed = polls.clone();
    let mut decoder = JpegDecoder::new(ZCursor::new(image.as_slice()));
    decoder.set_cancel(move || observed.fetch_add(1, Ordering::Relaxed) == 1);
    decoder.set_cancel_interval(8);
    let mut index = decoder.into_indexed().unwrap().unwrap();
    let (w, _) = index.dimensions(scale);
    for x in [w - 1..w, 0..w] {
        polls.store(0, Ordering::Relaxed);
        assert!(matches!(
            index.decode_region_into(scale, x.clone(), 0..1, &mut vec![0; x.len() * 3]),
            Err(DecodeErrors::Cancelled)
        ));
        compare(&mut index, &frame, scale, x, 0..1);
    }
}

#[test]
fn lazy_crops_and_strict_stripes_match_sequential() {
    use zune_core::{colorspace::ColorSpace, options::DecoderOptions};
    for &(name, source, _) in CASES {
        let color = match name {
            "region-cmyk" | "region-ycck" => ColorSpace::CMYK,
            "region-gray-dri7" => ColorSpace::Luma,
            _ => ColorSpace::RGB,
        };
        let n = color.num_components();
        let make = || {
            JpegDecoder::new_with_options(
                ZCursor::new(source),
                DecoderOptions::default().jpeg_set_out_colorspace(color),
            )
        };
        let mut reference = make();
        reference.decode_headers().unwrap();
        for scale in SCALES {
            let mut reader = make().into_lazy_indexed().unwrap().unwrap();
            let (w, h) = reader.dimensions(scale);
            let mut frame = vec![0; w * h * n];
            reference.decode_scaled_into(scale, &mut frame).unwrap();
            let mut next = 0;
            let index = make()
                .into_indexed_with_stripes(scale, |y, stripe| {
                    assert_eq!(y, next);
                    next += stripe.len() / (w * n);
                    assert_eq!(stripe, &frame[y * w * n..next * w * n], "{name} {scale:?}");
                    Ok(())
                })
                .unwrap()
                .unwrap();
            assert_eq!(next, h);
            assert_eq!(index.eoi_offset(), source.len());
            for (x, y) in [
                (0..1, 0..1),
                (w / 2..w, h / 3..h / 2 + 1),
                (w - 1..w, h - 1..h),
                (w / 3..w / 2 + 1, 0..h),
                (0..w, 0..h),
            ] {
                let mut out = vec![0; x.len() * y.len() * n];
                reader
                    .decode_region_into(scale, x.clone(), y.clone(), &mut out)
                    .unwrap();
                for (stripe, row) in out.chunks_exact(x.len() * n).zip(y) {
                    assert_eq!(
                        stripe,
                        &frame[(row * w + x.start) * n..(row * w + x.end) * n],
                        "{name} {scale:?}"
                    );
                }
            }
            assert_eq!(reader.eoi_offset(), Some(source.len()));
            let (nx, ny) = reader.mcu_dimensions();
            let mut next = 0;
            assert_eq!(
                reader
                    .decode_mcu_region_stripes(scale, 0..nx, 0..ny, |y, stripe| {
                        assert_eq!(y, next);
                        next += stripe.len() / (w * n);
                        assert_eq!(stripe, &frame[y * w * n..next * w * n]);
                        Ok(())
                    })
                    .unwrap(),
                nx * ny
            );
            assert_eq!(next, h);
        }
    }
}

#[test]
fn restart_structure_is_checked_now_and_whole_interval_entropy_on_visit() {
    let source = include_bytes!("images/region-gray-dri7.jpg");
    let rst = |code| source.windows(2).position(|p| p == [255, code]).unwrap();
    // Insert a plain entropy byte at the end of interval two. Its first
    // requested MCU still decodes, but strict padding at its end must fail.
    let mut image = source.to_vec();
    image.insert(rst(209), 0x55);
    let extent = image.len();
    image.extend_from_slice(b"container trailer\xff\xd9");
    let make = || JpegDecoder::new(ZCursor::new(&image));
    assert!(make().into_indexed().is_err());
    let mut lazy = make().into_lazy_indexed().unwrap().unwrap();
    assert_eq!(lazy.eoi_offset(), Some(extent));
    let mut rgb = [0; 3];
    assert_eq!(
        lazy.decode_region_into(JpegScale::Eighth, 0..1, 0..1, &mut rgb)
            .unwrap(),
        7
    );
    assert!(lazy
        .decode_region_into(JpegScale::Eighth, 7..8, 0..1, &mut rgb)
        .is_err());
    assert_eq!(
        lazy.decode_region_into(JpegScale::Eighth, 14..15, 0..1, &mut rgb)
            .unwrap(),
        7
    );

    for (offset, code, valid) in [
        (rst(208), 208, true),
        (rst(209), 210, false),
        (rst(217), 217, true),
    ] {
        let mut image = source.to_vec();
        image.splice(offset..offset + 2, [255, 255, 255, code]);
        assert_eq!(
            JpegDecoder::new(ZCursor::new(image))
                .into_lazy_indexed()
                .is_ok(),
            valid
        );
    }
    let mut missing = source.to_vec();
    missing.drain(rst(208)..rst(208) + 2);
    let mut extra = source.to_vec();
    extra.splice(rst(217)..rst(217), [255, 208]);
    let mut filled_stuff = source.to_vec();
    let sos = source.windows(2).position(|p| p == [255, 218]).unwrap();
    let stuffed = sos
        + source[sos..]
            .windows(2)
            .position(|p| p == [255, 0])
            .unwrap();
    filled_stuff.insert(stuffed, 255);
    let mut bad_trailer = source[..source.len() - 2].to_vec();
    bad_trailer.extend([255, 254, 0, 3, 42]);
    for image in [missing, extra, filled_stuff, bad_trailer] {
        assert!(JpegDecoder::new(ZCursor::new(image))
            .into_lazy_indexed()
            .is_err());
    }
}

#[test]
fn borrowed_stripe_poll_cancels_indexed_seek_prefix() {
    use core::cell::Cell;
    use zune_jpeg::errors::DecodeErrors;

    let source = include_bytes!("images/region-444_65x67.jpg");
    let scale = JpegScale::Eighth;
    let mut decoder = JpegDecoder::new(ZCursor::new(source));
    decoder.set_cancel_interval(2);
    let mut reader = decoder.into_indexed().unwrap().unwrap();
    let (nx, ny) = reader.mcu_dimensions();
    let polls = Cell::new(0);
    let cancel = || {
        polls.set(polls.get() + 1);
        polls.get() == 2
    };
    assert!(matches!(
        reader.decode_mcu_region_stripes_with_poll(
            scale,
            nx - 1..nx,
            ny - 1..ny,
            &cancel,
            |_, _| { panic!("cancelled prefix reached the requested stripe") }
        ),
        Err(DecodeErrors::Cancelled)
    ));

    let mut pixels = Vec::new();
    reader
        .decode_mcu_region_stripes_with_poll(
            scale,
            nx - 1..nx,
            ny - 1..ny,
            &|| false,
            |y, stripe| {
                assert_eq!(y, ny - 1);
                pixels.extend_from_slice(stripe);
                Ok(())
            },
        )
        .unwrap();
    let mut expected = vec![0; nx * ny * 3];
    JpegDecoder::new(ZCursor::new(source))
        .decode_scaled_into(scale, &mut expected)
        .unwrap();
    assert_eq!(pixels, expected[expected.len() - 3..]);
}

#[test]
fn borrowed_stripe_poll_resumes_lazy_prefix_from_a_checkpoint() {
    use core::cell::Cell;
    use zune_jpeg::errors::DecodeErrors;

    let source = include_bytes!("images/region-420.jpg");
    let scale = JpegScale::Eighth;
    let mut decoder = JpegDecoder::new(ZCursor::new(source));
    decoder.set_cancel_interval(1);
    let mut reader = decoder.into_lazy_indexed().unwrap().unwrap();
    let (nx, ny) = reader.mcu_dimensions();
    let (w, h) = reader.dimensions(scale);
    let (_, dy) = reader.mcu_size(scale);
    let rows = ny - 1..ny;
    let polls = Cell::new(0);
    let cancel = || {
        polls.set(polls.get() + 1);
        polls.get() == 2 * nx + 2
    };
    assert!(matches!(
        reader.decode_mcu_region_stripes_with_poll(scale, 0..nx, rows.clone(), &cancel, |_, _| {
            panic!("cancelled prefix reached the requested stripe")
        }),
        Err(DecodeErrors::Cancelled)
    ));
    assert!(reader.checkpoint_bytes() > 0);

    let mut pixels = Vec::new();
    let first_y = rows.start * dy;
    let visited = reader
        .decode_mcu_region_stripes_with_poll(scale, 0..nx, rows, &|| false, |y, stripe| {
            assert_eq!(y, first_y + pixels.len() / (w * 3));
            pixels.extend_from_slice(stripe);
            Ok(())
        })
        .unwrap();
    assert!(visited <= (ny - 2) * nx);
    let mut expected = vec![0; w * h * 3];
    JpegDecoder::new(ZCursor::new(source))
        .decode_scaled_into(scale, &mut expected)
        .unwrap();
    assert_eq!(pixels, expected[first_y * w * 3..]);
}

#[test]
fn sparse_frontier_reuses_prefix_and_retries_after_cancellation() {
    use std::cell::Cell;
    use zune_jpeg::errors::DecodeErrors;
    let source = include_bytes!("images/region-420.jpg");
    let make = || JpegDecoder::new(ZCursor::new(source));
    let mut decoder = make();
    decoder.set_cancel_interval(1);
    let mut reader = decoder.into_lazy_indexed().unwrap().unwrap();
    let scale = JpegScale::Eighth;
    let (nx, ny) = reader.mcu_dimensions();
    let (w, h) = reader.dimensions(scale);
    let (_, dy) = reader.mcu_size(scale);
    assert_eq!(reader.eoi_offset(), None);
    assert_eq!(reader.checkpoint_bytes(), 0);
    let mut pixels = vec![0; w * h * 3];
    assert_eq!(
        reader
            .decode_region_into(scale, 0..w, 0..dy, &mut pixels)
            .unwrap(),
        nx
    );
    assert_eq!(
        reader
            .decode_region_into(scale, 0..w, dy..2 * dy, &mut pixels)
            .unwrap(),
        nx
    );
    assert_eq!(reader.eoi_offset(), None);

    let polls = Cell::new(0);
    pixels.fill(0x5a);
    assert!(matches!(
        reader.decode_region_into_with_poll(scale, 0..w, 0..h, &mut pixels, &|| {
            polls.set(polls.get() + 1);
            polls.get() == 3 * nx + 2
        }),
        Err(DecodeErrors::Cancelled)
    ));
    assert!(pixels[..3 * w * dy * 3].iter().all(|&b| b == 0));
    assert!(pixels[3 * w * dy * 3..].iter().all(|&b| b == 0x5a));
    let mut reference = make();
    let mut expected = vec![0; pixels.len()];
    reference.decode_scaled_into(scale, &mut expected).unwrap();
    assert_eq!(
        reader
            .decode_region_into(scale, 0..w, 0..h, &mut pixels)
            .unwrap(),
        nx * ny
    );
    assert_eq!(pixels, expected);
    assert_eq!(reader.eoi_offset(), Some(source.len()));
    assert!(reader.checkpoint_bytes() <= 2 * 1024 * 1024);
    let count = reader
        .decode_region_into(scale, w - 1..w, 0..1, &mut pixels)
        .unwrap();
    assert!(count <= 32);
}

#[test]
fn wide_stripes_visit_each_mcu_once_and_callback_errors_propagate() {
    use zune_core::{colorspace::ColorSpace, options::DecoderOptions};
    use zune_jpeg::errors::DecodeErrors;
    let source = include_bytes!("images/region-gray-dri7.jpg");
    let marker = |code| source.windows(2).position(|p| p == [255, code]).unwrap();
    let sof = marker(192);
    let sos = marker(218);
    let start = sos + 2 + usize::from(u16::from_be_bytes([source[sos + 2], source[sos + 3]]));
    let interval = &source[start..marker(208)];
    let mut image = source[..start].to_vec();
    image[sof + 5..sof + 9].copy_from_slice(&[0, 39, 0x36, 0xb0]); // 14,000 by 39
    for i in 0..1250 {
        if i > 0 {
            image.extend([255, 208 + ((i - 1) % 8) as u8]);
        }
        image.extend_from_slice(interval);
    }
    image.extend([255, 217]);
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    let polls = Arc::new(AtomicUsize::new(0));
    let make = || {
        let mut d = JpegDecoder::new_with_options(
            ZCursor::new(&image),
            DecoderOptions::default()
                .set_max_width(14000)
                .jpeg_set_out_colorspace(ColorSpace::Luma),
        );
        d.set_cancel_interval(1);
        let count = polls.clone();
        d.set_cancel(move || {
            count.fetch_add(1, Ordering::Relaxed);
            false
        });
        d
    };
    let expected = make().decode().unwrap();
    assert!(matches!(
        make().into_indexed_with_stripes(JpegScale::Full, |row, _| {
            if row > 0 {
                Err(DecodeErrors::Cancelled)
            } else {
                Ok(())
            }
        }),
        Err(DecodeErrors::Cancelled)
    ));
    macro_rules! check {
        ($reader:expr) => {{
            let mut reader = $reader.unwrap().unwrap();
            let (nx, ny) = reader.mcu_dimensions();
            let mut pixels = Vec::new();
            assert!(matches!(
                reader.decode_mcu_region_stripes(JpegScale::Full, 0..nx, 0..ny, |_, _| Err(
                    DecodeErrors::Cancelled
                )),
                Err(DecodeErrors::Cancelled)
            ));
            polls.store(0, Ordering::Relaxed);
            let visits = reader
                .decode_mcu_region_stripes(JpegScale::Full, 0..nx, 0..ny, |row, stripe| {
                    assert_eq!(row * 14000, pixels.len());
                    pixels.extend_from_slice(stripe);
                    Ok(())
                })
                .unwrap();
            assert_eq!(polls.load(Ordering::Relaxed), 8750);
            assert_eq!(visits, 8750);
            assert_eq!(pixels, expected);
            pixels.fill(0);
            assert_eq!(
                reader
                    .decode_region_into(JpegScale::Full, 0..14000, 0..39, &mut pixels)
                    .unwrap(),
                visits
            );
            assert_eq!(pixels, expected);
        }};
    }
    check!(make().into_indexed());
    check!(make().into_lazy_indexed());
}

#[test]
fn sparse_trailer_can_cancel_after_redefining_scan_tables() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    use zune_jpeg::errors::DecodeErrors;
    let source = include_bytes!("images/region-420.jpg");
    let mut image = source[..source.len() - 2].to_vec();
    // Redefine DC table 0 and the restart interval before the cancellation poll.
    image.extend([255, 196, 0, 20, 0, 1]);
    image.extend([0; 15]);
    image.extend([11, 255, 221, 0, 4, 0, 7, 255, 254, 0, 3, 42, 255, 217]);
    let extent = image.len();
    image.extend_from_slice(b"trailing container");
    let mut decoder = JpegDecoder::new(ZCursor::new(&image));
    let checks = Arc::new(AtomicUsize::new(0));
    let count = checks.clone();
    decoder.set_cancel(move || {
        count.load(Ordering::Relaxed) > 0 && count.fetch_add(1, Ordering::Relaxed) == 4
    });
    decoder.set_cancel_interval(usize::MAX);
    let mut reader = decoder.into_lazy_indexed().unwrap().unwrap();
    let (nx, ny) = reader.mcu_dimensions();
    let scale = JpegScale::Eighth;
    let mut frame = Vec::new();
    assert!(matches!(
        reader.decode_mcu_region_stripes(scale, 0..nx, 0..ny, |_, _| {
            checks.store(1, Ordering::Relaxed);
            Ok(())
        }),
        Err(DecodeErrors::Cancelled)
    ));
    assert_eq!(reader.eoi_offset(), None);
    checks.store(0, Ordering::Relaxed);
    reader
        .decode_mcu_region_stripes(scale, 0..nx, 0..ny, |_, stripe| {
            frame.extend_from_slice(stripe);
            Ok(())
        })
        .unwrap();
    assert_eq!(reader.eoi_offset(), Some(extent));
    let mut expected = vec![0; frame.len()];
    JpegDecoder::new(ZCursor::new(source))
        .decode_scaled_into(scale, &mut expected)
        .unwrap();
    assert_eq!(frame, expected);
}

#[test]
fn sparse_corruption_after_initial_region_is_deferred() {
    let source = include_bytes!("images/region-420.jpg");
    let broken = &source[..source.len() / 2];
    let make = || JpegDecoder::new(ZCursor::new(broken));
    assert!(make().into_indexed().is_err());
    let mut reader = make().into_lazy_indexed().unwrap().unwrap();
    let (w, h) = reader.dimensions(JpegScale::Eighth);
    let mut rgb = [0; 3];
    reader
        .decode_region_into(JpegScale::Eighth, 0..1, 0..1, &mut rgb)
        .unwrap();
    assert!(reader
        .decode_region_into(JpegScale::Eighth, w - 1..w, h - 1..h, &mut rgb)
        .is_err());
    assert_eq!(reader.eoi_offset(), None);
}
