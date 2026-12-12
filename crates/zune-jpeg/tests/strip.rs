use zune_core::{bytestream::ZCursor, options::DecoderOptions};
use zune_jpeg::{JpegDecoder, JpegScale, ScanlineReadStatus, ScanlineStatus};

fn parity(data: &[u8]) {
    parity_with(data, DecoderOptions::default(), true);
}

fn parity_with(data: &[u8], base: DecoderOptions, finite: bool) {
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
        parity_at_scale(data, base, finite, scale);
    }
}

fn parity_at_scale(data: &[u8], base: DecoderOptions, finite: bool, scale: JpegScale) {
    let options = base.jpeg_set_scale(scale);
    let mut reference = JpegDecoder::new_with_options(ZCursor::new(data), options);
    let expected = reference.decode().unwrap();
    let coded = reference.dimensions();
    let scaled = reference.output_dimensions();
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    let mut session = if finite {
        decoder.scanline_output_complete()
    } else {
        decoder.scanline_output()
    };
    assert_eq!(session.start().unwrap(), ScanlineStatus::Ready);
    assert_eq!(session.dimensions(), coded);
    assert_eq!(session.scaled_dimensions(), scaled);
    assert!(session.workspace_bytes().is_some());
    let stride = session.output_row_bytes().unwrap();
    let mut row = vec![0; stride];
    for (y, expected) in expected.chunks_exact(stride).enumerate() {
        assert_eq!(
            session
                .read_scanlines(&mut row, stride)
                .unwrap_or_else(|e| panic!("{scale:?} row {y}: {e}")),
            ScanlineReadStatus::RowsProcessed { rows: 1 }
        );
        assert_eq!(row, expected, "{scale:?} row {y}");
    }
    assert_eq!(session.finish().unwrap(), ScanlineStatus::Complete);
}

#[test]
fn progressive_restart() {
    parity(include_bytes!(
        "../../../test-images/jpeg/progressive_restart_420.jpg"
    ));
}

#[test]
fn parity_non_interleaved_420_64x64() {
    parity(include_bytes!(
        "../../../test-images/jpeg/non_interleaved_420_64x64.jpg"
    ));
}

#[test]
fn parity_restart_non_interleaved_422_333x257() {
    parity(include_bytes!(
        "../../../test-images/jpeg/restart_non_interleaved_422_333x257.jpg"
    ));
}

#[test]
fn parity_progressive_444_65x67() {
    parity(include_bytes!(
        "../../../test-images/jpeg/progressive_444_65x67.jpg"
    ));
}

#[test]
fn parity_progressive_422_65x67() {
    parity(include_bytes!(
        "../../../test-images/jpeg/progressive_422_65x67.jpg"
    ));
}

#[test]
fn parity_progressive_440_65x65() {
    parity(include_bytes!(
        "../../../test-images/jpeg/progressive_440_65x65.jpg"
    ));
}

#[test]
fn parity_down_sampled_grayscale_prog() {
    parity(include_bytes!(
        "../../../test-images/jpeg/down_sampled_grayscale_prog.jpg"
    ));
}

#[test]
fn parity_kiara_limited_progressive_four_components() {
    parity(include_bytes!(
        "../../../test-images/jpeg/Kiara_limited_progressive_four_components.jpg"
    ));
}

#[test]
fn parity_2029() {
    parity(include_bytes!("../../../test-images/jpeg/2029.jpg"));
}

#[test]
fn odd_restart_progression_and_table_redefinitions() {
    let source = include_bytes!("images/progressive-420-restart-65x67.jpg");
    parity(source);
    parity_with(
        source,
        DecoderOptions::default().set_strict_mode(true),
        true,
    );
    let at = source
        .windows(2)
        .enumerate()
        .filter(|(_, b)| *b == [255, 218])
        .nth(1)
        .unwrap()
        .0;
    let mut changed = source.to_vec();
    let mut dqt = vec![255, 219, 0, 67, 0];
    dqt.extend_from_slice(&[7; 64]);
    changed.splice(at..at, dqt);
    parity(&changed);
}

#[test]
fn incomplete_final_scan() {
    let data = include_bytes!("images/progressive-420-restart-65x67.jpg");
    let cut = &data[..data.len() - 13];
    parity(cut);
    let options = DecoderOptions::default().set_strict_mode(true);
    let error = JpegDecoder::new_with_options(ZCursor::new(cut), options)
        .decode()
        .unwrap_err();
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(cut), options);
    let mut session = decoder.scanline_output_complete();
    let actual = session.start().unwrap_err();
    assert_eq!(error.is_recoverable_eof(), actual.is_recoverable_eof());
}

#[test]
fn cancellation_can_resume_a_stripe() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    let data = include_bytes!("images/progressive-420-restart-65x67.jpg");
    let expected = JpegDecoder::new(ZCursor::new(data)).decode().unwrap();
    let polls = Arc::new(AtomicUsize::new(usize::MAX));
    let check = Arc::clone(&polls);
    let mut decoder = JpegDecoder::new(ZCursor::new(data));
    decoder.set_cancel(move || check.fetch_sub(1, Ordering::SeqCst) == 1);
    decoder.set_cancel_interval(1);
    let mut session = decoder.scanline_output_complete();
    session.start().unwrap();
    let stride = session.output_row_bytes().unwrap();
    let mut rows = vec![0xCD; stride * 18];
    polls.store(6, Ordering::SeqCst);
    assert!(matches!(
        session.read_scanlines(&mut rows, stride),
        Err(zune_jpeg::errors::DecodeErrors::Cancelled)
    ));
    assert!(rows.iter().all(|&b| b == 0xCD));
    assert_eq!(session.output_scanline(), 0);
    for row in expected.chunks_exact(stride) {
        assert_eq!(
            session.read_scanlines(&mut rows[..stride], stride).unwrap(),
            ScanlineReadStatus::RowsProcessed { rows: 1 }
        );
        assert_eq!(row, &rows[..stride]);
    }
    assert_eq!(session.finish().unwrap(), ScanlineStatus::Complete);
}

#[test]
#[cfg(feature = "arith")]
fn arithmetic_progressive_with_restarts() {
    parity(include_bytes!(
        "../../../test-images/jpeg/arith/prog-restart.jpg"
    ));
}

#[test]
fn growing_mode_scaled_sessions() {
    for data in [
        include_bytes!("images/progressive-420-restart-65x67.jpg").as_slice(),
        include_bytes!("../../../test-images/jpeg/non_interleaved_420_64x64.jpg"),
        include_bytes!("../../../test-images/jpeg/down_sampled_grayscale_prog.jpg"),
    ] {
        parity_with(data, DecoderOptions::default(), false);
    }
}

#[test]
fn converted_colorspaces() {
    use zune_core::colorspace::ColorSpace;
    for color in [ColorSpace::YCbCr, ColorSpace::RGBA, ColorSpace::Luma] {
        parity_with(
            include_bytes!("images/progressive-420-restart-65x67.jpg"),
            DecoderOptions::default().jpeg_set_out_colorspace(color),
            true,
        );
    }
    for data in [
        include_bytes!("images/progressive-cmyk.jpg").as_slice(),
        include_bytes!("images/progressive-ycck.jpg"),
    ] {
        for color in [ColorSpace::RGB, ColorSpace::RGBA, ColorSpace::CMYK] {
            parity_with(
                data,
                DecoderOptions::default().jpeg_set_out_colorspace(color),
                true,
            );
        }
    }
}

#[test]
fn explicit_full_scale_overrides_half() {
    let source = include_bytes!("images/progressive-420-restart-65x67.jpg");
    let full = JpegDecoder::new(ZCursor::new(source)).decode().unwrap();
    let options = DecoderOptions::default().jpeg_set_scale(JpegScale::Half);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(source), options);
    let half = decoder.decode().unwrap();
    assert_eq!(decoder.decoded_output_bytes(), Some(half.len()));
    assert_eq!(decoder.decoded_scanlines(), Some(34));
    let mut result = vec![0; full.len()];
    decoder
        .decode_scaled_into(JpegScale::Full, &mut result)
        .unwrap();
    assert_eq!(result, full);
    assert_eq!(decoder.decoded_output_bytes(), Some(full.len()));
    assert_eq!(decoder.decoded_scanlines(), Some(67));
    assert_eq!(decoder.decode().unwrap(), half);
    assert_eq!(decoder.decoded_output_bytes(), Some(half.len()));
    assert_eq!(decoder.decoded_scanlines(), Some(34));
}

#[test]
fn truncated_sequential_last_scan() {
    let source = include_bytes!("../../../test-images/jpeg/non_interleaved_420_64x64.jpg");
    for missing in [2, 3, 13, 30, 50] {
        parity(&source[..source.len() - missing]);
    }
}

#[test]
fn truncated_single_scan() {
    let source = include_bytes!("../../../test-images/jpeg/2029.jpg");
    for missing in [2, 13, 4096] {
        parity(&source[..source.len() - missing]);
    }
}

#[test]
fn fractional_vertical_sampling() {
    let source = include_bytes!("images/progressive-fractional-17x121.jpg");
    parity_at_scale(
        source,
        DecoderOptions::default().jpeg_set_out_colorspace(zune_core::colorspace::ColorSpace::Luma),
        true,
        JpegScale::Full,
    );
    for scale in [
        JpegScale::Eighth,
        JpegScale::Quarter,
        JpegScale::ThreeEighths,
        JpegScale::Half,
        JpegScale::FiveEighths,
        JpegScale::ThreeQuarters,
        JpegScale::SevenEighths,
    ] {
        for finite in [true, false] {
            parity_at_scale(source, DecoderOptions::default(), finite, scale);
        }
    }
}

#[test]
fn fixed_height_dnl_between_progressive_scans() {
    let source = include_bytes!("images/progressive-420-restart-65x67.jpg");
    let complete = JpegDecoder::new(ZCursor::new(source)).decode().unwrap();
    let at = source
        .windows(2)
        .enumerate()
        .filter(|(_, b)| *b == [255, 218])
        .nth(1)
        .unwrap()
        .0;
    let mut image = source.to_vec();
    image.splice(at..at, [255, 220, 0, 4, 0, 67]);
    parity(&image);
    let strict = DecoderOptions::default().set_strict_mode(true);
    for lines in [0, 68] {
        image[at + 5] = lines;
        // Lenient progressive stops adding further scans and matches packed output.
        parity(&image);
        let partial = JpegDecoder::new(ZCursor::new(&image)).decode().unwrap();
        assert_ne!(partial, complete);
        // Strict mode still rejects mismatched fixed-height DNL.
        assert!(JpegDecoder::new_with_options(ZCursor::new(&image), strict)
            .decode()
            .is_err());
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&image), strict);
        assert!(decoder.scanline_output_complete().start().is_err());
    }
}

#[test]
fn indexed_sequential_metadata_limit() {
    let source = include_bytes!("../../../test-images/jpeg/non_interleaved_420_64x64.jpg");
    let at = source.windows(2).rposition(|b| b == [255, 218]).unwrap();
    let mut image = source.to_vec();
    image.splice(at..at, [255, 254, 0, 2].repeat(64));
    let mut decoder = JpegDecoder::new(ZCursor::new(&image));
    assert_eq!(
        decoder.scanline_output_complete().start().unwrap(),
        ScanlineStatus::Ready
    );
    image.splice(at..at, [255, 254, 0, 2]);
    let mut decoder = JpegDecoder::new(ZCursor::new(&image));
    let error = decoder.scanline_output_complete().start().unwrap_err();
    assert!(error.to_string().contains("Too many markers"));
}

#[test]
fn early_eoi_progressive_dc_and_ac_refinement_match_packed() {
    // 8x32 RGB progressive DC-only image (1x4 MCUs = 12 DC codes total),
    // ending after 8 DC codes with EOI.
    // DC table 0: 1-bit `0` -> symbol 0 (diff 0), 2-bit `10` -> symbol 6 (6 extra bits -> 8 bits).
    let mut dc_early_eoi = vec![0xFF, 0xD8, 0xFF, 0xDB, 0, 67, 0];
    dc_early_eoi.extend_from_slice(&[1; 64]);
    dc_early_eoi.extend_from_slice(&[
        0xFF, 0xC2, 0, 17, 8, 0, 32, 0, 8, 3, b'R', 0x11, 0, b'G', 0x11, 0, b'B', 0x11, 0,
    ]);
    // DHT DC table 0: 1 code of len 1 (sym 0), 1 code of len 2 (sym 6).
    dc_early_eoi.extend_from_slice(&[0xFF, 0xC4, 0, 21, 0x00, 1, 1]);
    dc_early_eoi.extend_from_slice(&[0; 14]);
    dc_early_eoi.extend_from_slice(&[0, 6]);
    // Interleaved DC SOS for R, G, B (ss=0, se=0, ah=0, al=0).
    dc_early_eoi.extend_from_slice(&[
        0xFF, 0xDA, 0, 12, 3, b'R', 0, b'G', 0, b'B', 0, 0, 0, 0,
    ]);
    // 8 DC codes, each 8 bits (`10` + 6-bit value):
    // MCU 0: R=+48 (0xB0), G=-48 (0x8F), B=+40 (0xA8)
    // MCU 1: R=-32 (0x9F), G=+32 (0xA0), B=-32 (0x9F)
    // MCU 2: R=+32 (0xA0), G=-32 (0x9F)  [B and all of MCU 3 are past EOI]
    dc_early_eoi.extend_from_slice(&[0xB0, 0x8F, 0xA8, 0x9F, 0xA0, 0x9F, 0xA0, 0x9F]);
    dc_early_eoi.extend_from_slice(&[0xFF, 0xD9]);

    parity(&dc_early_eoi);
    let full_pixels = JpegDecoder::new(ZCursor::new(&dc_early_eoi)).decode().unwrap();
    assert!(full_pixels.iter().any(|&b| b != 128));

    let strict = DecoderOptions::default().set_strict_mode(true);
    assert!(JpegDecoder::new_with_options(ZCursor::new(&dc_early_eoi), strict)
        .decode()
        .is_err());
    for scale in [JpegScale::Full, JpegScale::Half] {
        let mut decoder =
            JpegDecoder::new_with_options(ZCursor::new(&dc_early_eoi), strict.jpeg_set_scale(scale));
        let mut session = decoder.scanline_output_complete();
        let res = session.start().and_then(|_| session.finish());
        assert!(res.is_err(), "strict early-EOI DC should fail at {scale:?}");
    }

    // Truncated final AC refinement scan with EOI (both with and without restarts).
    for (source, cut_from_end) in [
        (
            include_bytes!("images/progressive-420-restart-65x67.jpg").as_slice(),
            200usize,
        ),
        (
            include_bytes!("../../../test-images/jpeg/progressive_444_65x67.jpg").as_slice(),
            30usize,
        ),
    ] {
        let mut truncated = source[..source.len() - cut_from_end].to_vec();
        truncated.extend_from_slice(&[0xFF, 0xD9]);
        parity(&truncated);
        assert!(JpegDecoder::new_with_options(ZCursor::new(&truncated), strict)
            .decode()
            .is_err());
        for scale in [JpegScale::Full, JpegScale::Half] {
            let mut decoder = JpegDecoder::new_with_options(
                ZCursor::new(&truncated),
                strict.jpeg_set_scale(scale),
            );
            let mut session = decoder.scanline_output_complete();
            let res = session.start().and_then(|_| session.finish());
            assert!(
                res.is_err(),
                "strict truncated AC refinement with EOI should fail at {scale:?}"
            );
        }
    }
}

#[test]
fn sequential_multi_sos_inter_scan_dnl() {
    let source = include_bytes!("../../../test-images/jpeg/non_interleaved_420_64x64.jpg");
    // First scan ends at the inter-scan DHT marker (offset 512), before the second SOS.
    let first_sos = source.windows(2).position(|b| b == [0xFF, 0xDA]).unwrap();
    let first_scan_end = first_sos
        + 2
        + usize::from(u16::from_be_bytes([source[first_sos + 2], source[first_sos + 3]]))
        + source[first_sos
            + 2
            + usize::from(u16::from_be_bytes([source[first_sos + 2], source[first_sos + 3]]))..]
            .windows(2)
            .position(|b| b[0] == 0xFF && b[1] != 0x00 && !(0xD0..=0xD7).contains(&b[1]))
            .unwrap();
    let strict = DecoderOptions::default().set_strict_mode(true);
    for height in [64u8, 65u8] {
        let mut image = source.to_vec();
        image.splice(first_scan_end..first_scan_end, [0xFF, 0xDC, 0, 4, 0, height]);
        // Lenient: parity across all scales (Full -> neutral 128, reduced -> scan 0 + neutral).
        parity(&image);
        parity_at_scale(&image, DecoderOptions::default(), false, JpegScale::Half);
        let full = JpegDecoder::new(ZCursor::new(&image)).decode().unwrap();
        assert!(full.iter().all(|&b| b == 128));
        // Strict: both packed and indexed scanlines reject matching and mismatched DNL.
        for scale in [JpegScale::Full, JpegScale::Half] {
            let options = strict.jpeg_set_scale(scale);
            assert!(
                JpegDecoder::new_with_options(ZCursor::new(&image), options)
                    .decode()
                    .is_err(),
                "strict packed should reject DNL height {height} at {scale:?}"
            );
            let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&image), options);
            assert!(
                decoder.scanline_output_complete().start().is_err(),
                "strict indexed should reject DNL height {height} at {scale:?}"
            );
        }
    }
    // After an inter-scan metadata marker (DHT), DNL reaches advance_to_next_sos:
    // matching height succeeds and mismatched height fails in both packed and indexed paths.
    let second_sos = source
        .windows(2)
        .enumerate()
        .filter(|(_, b)| *b == [0xFF, 0xDA])
        .nth(1)
        .unwrap()
        .0;
    let mut matching_after_dht = source.to_vec();
    matching_after_dht.splice(second_sos..second_sos, [0xFF, 0xDC, 0, 4, 0, 64]);
    parity(&matching_after_dht);
    parity_with(&matching_after_dht, strict, true);

    let mut mismatched_after_dht = source.to_vec();
    mismatched_after_dht.splice(second_sos..second_sos, [0xFF, 0xDC, 0, 4, 0, 65]);
    assert!(JpegDecoder::new(ZCursor::new(&mismatched_after_dht)).decode().is_err());
    let mut decoder = JpegDecoder::new(ZCursor::new(&mismatched_after_dht));
    assert!(decoder.scanline_output_complete().start().is_err());
}

#[test]
fn sequential_multi_sos_trailing_com_and_extra_sos() {
    let source = include_bytes!("../../../test-images/jpeg/non_interleaved_420_64x64.jpg");
    let eoi = source.len() - 2;
    let extra_sos = [0xFF, 0xDA, 0, 8, 1, 1, 0, 0, 63, 0, 0];
    let mut image = source.to_vec();
    image.splice(eoi..eoi, [0xFF, 0xFE, 0, 4, b'o', b'k'].into_iter().chain(extra_sos));

    // Lenient: stops before parsing extra trailing SOS and matches packed output.
    parity(&image);
    let baseline = JpegDecoder::new(ZCursor::new(source)).decode().unwrap();
    let with_extra = JpegDecoder::new(ZCursor::new(&image)).decode().unwrap();
    assert_eq!(with_extra, baseline);

    // Strict: rejects extra trailing SOS.
    let strict = DecoderOptions::default().set_strict_mode(true);
    for scale in [JpegScale::Full, JpegScale::Half] {
        let options = strict.jpeg_set_scale(scale);
        assert!(JpegDecoder::new_with_options(ZCursor::new(&image), options)
            .decode()
            .is_err());
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&image), options);
        assert!(decoder.scanline_output_complete().start().is_err());
    }

    // 64-marker inter-scan limit still applies before an extra trailing SOS.
    let mut at_limit = source.to_vec();
    at_limit.splice(
        eoi..eoi,
        [0xFF, 0xFE, 0, 2].repeat(64).into_iter().chain(extra_sos),
    );
    parity(&at_limit);

    let mut over_limit = source.to_vec();
    over_limit.splice(
        eoi..eoi,
        [0xFF, 0xFE, 0, 2].repeat(65).into_iter().chain(extra_sos),
    );
    let mut decoder = JpegDecoder::new(ZCursor::new(&over_limit));
    let err = decoder.scanline_output_complete().start().unwrap_err();
    assert!(err.to_string().contains("Too many markers"));
}

#[test]
fn terminated_strip_propagates_seek_error_before_neutral() {
    use std::cell::Cell;
    use std::rc::Rc;
    use zune_core::bytestream::{ZByteIoError, ZByteReaderTrait, ZSeekFrom};

    struct FailSeekReader<'a> {
        inner: ZCursor<&'a [u8]>,
        fail_seek: Rc<Cell<bool>>,
    }
    impl ZByteReaderTrait for FailSeekReader<'_> {
        fn read_byte_no_error(&mut self) -> u8 {
            self.inner.read_byte_no_error()
        }
        fn read_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), ZByteIoError> {
            self.inner.read_exact_bytes(buf)
        }
        fn read_bytes(&mut self, buf: &mut [u8]) -> Result<usize, ZByteIoError> {
            self.inner.read_bytes(buf)
        }
        fn peek_bytes(&mut self, buf: &mut [u8]) -> Result<usize, ZByteIoError> {
            self.inner.peek_bytes(buf)
        }
        fn peek_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), ZByteIoError> {
            self.inner.peek_exact_bytes(buf)
        }
        fn z_position(&mut self) -> Result<u64, ZByteIoError> {
            self.inner.z_position()
        }
        fn z_seek(&mut self, from: ZSeekFrom) -> Result<u64, ZByteIoError> {
            if self.fail_seek.get() {
                return Err(ZByteIoError::Generic("injected seek failure"));
            }
            self.inner.z_seek(from)
        }
        fn is_eof(&mut self) -> Result<bool, ZByteIoError> {
            self.inner.is_eof()
        }
        fn read_remaining(&mut self, sink: &mut Vec<u8>) -> Result<usize, ZByteIoError> {
            self.inner.read_remaining(sink)
        }
    }

    let source = include_bytes!("../../../test-images/jpeg/non_interleaved_420_64x64.jpg");
    let first_sos = source.windows(2).position(|b| b == [0xFF, 0xDA]).unwrap();
    let first_data = first_sos + 2 + usize::from(u16::from_be_bytes([source[first_sos + 2], source[first_sos + 3]]));
    let first_scan_end = first_data
        + source[first_data..]
            .windows(2)
            .position(|b| b[0] == 0xFF && b[1] != 0x00 && !(0xD0..=0xD7).contains(&b[1]))
            .unwrap();
    let mut image = source.to_vec();
    image.splice(first_scan_end..first_scan_end, [0xFF, 0xDC, 0, 4, 0, 64]);

    let fail_seek = Rc::new(Cell::new(false));
    let reader = FailSeekReader {
        inner: ZCursor::new(&image),
        fail_seek: Rc::clone(&fail_seek),
    };
    let mut decoder = JpegDecoder::new(reader);
    let mut session = decoder.scanline_output_complete();
    assert_eq!(session.start().unwrap(), ScanlineStatus::Ready);
    let stride = session.output_row_bytes().unwrap();
    let mut row = vec![0xAA; stride];
    fail_seek.set(true);
    let err = session.read_scanlines(&mut row, stride).unwrap_err();
    assert!(matches!(err, zune_jpeg::errors::DecodeErrors::IoErrors(_)));
    assert!(row.iter().all(|&b| b == 0xAA));
}

#[test]
fn lenient_progressive_intermediate_scan_error_stops_later_scans() {
    // 8x16 RGB progressive image (2 stripes):
    // - Scan 0: DC first (al=4, shifts DC by 16) -> valid all-zero DC (neutral 128).
    // - Scan 1: AC first (ss=1..63) -> invalid Huffman code `0xFF 0x00` fails on stripe 0.
    // - Scan 2: DC refine (ah=4, al=3) -> all 1-bits (`0xFF 0x00`), which would shift every
    //   pixel by +8 if executed after scan 1's failure.
    let mut image = vec![0xFF, 0xD8, 0xFF, 0xDB, 0, 67, 0];
    image.extend_from_slice(&[1; 64]);
    image.extend_from_slice(&[
        0xFF, 0xC2, 0, 17, 8, 0, 16, 0, 8, 3, b'R', 0x11, 0, b'G', 0x11, 0, b'B', 0x11, 0,
    ]);
    // DC table 0 and AC table 0: only 1-bit `0` -> symbol 0 (so `1...` is a bad Huffman code).
    for class_id in [0x00u8, 0x10] {
        image.extend_from_slice(&[0xFF, 0xC4, 0, 20, class_id, 1]);
        image.extend_from_slice(&[0; 16]);
    }
    // Scan 0: interleaved DC first (al=4), 6 zero bits + 1-bit padding (0x03).
    image.extend_from_slice(&[0xFF, 0xDA, 0, 12, 3, b'R', 0, b'G', 0, b'B', 0, 0, 0, 0x04, 0x03]);
    // Scan 1: AC first for R with bad Huffman code `0xFF 0x00`.
    image.extend_from_slice(&[0xFF, 0xDA, 0, 8, 1, b'R', 0, 1, 63, 0x00, 0xFF, 0x00]);
    // Scan 2: interleaved DC refine (ah=4, al=3) with all-1 bits.
    image.extend_from_slice(&[
        0xFF, 0xDA, 0, 12, 3, b'R', 0, b'G', 0, b'B', 0, 0, 0, 0x43, 0xFF, 0x00,
    ]);
    image.extend_from_slice(&[0xFF, 0xD9]);

    let expected = JpegDecoder::new(ZCursor::new(&image)).decode().unwrap();
    assert!(expected.iter().all(|&b| b == 128));
    parity(&image);
}

#[test]
fn lenient_sequential_eof_after_inter_scan_marker_while_components_missing() {
    let source = include_bytes!("../../../test-images/jpeg/non_interleaved_420_64x64.jpg");
    // Offset 545 is immediately after the first inter-scan DHT marker (512..545),
    // while Cb and Cr scans are still missing.
    let cut = &source[..545];
    for scale in [JpegScale::Full, JpegScale::Half] {
        let options = DecoderOptions::default().jpeg_set_scale(scale);
        let packed_err = JpegDecoder::new_with_options(ZCursor::new(cut), options)
            .decode()
            .unwrap_err();
        assert!(packed_err.is_recoverable_eof(), "packed {scale:?}: {packed_err}");
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(cut), options);
        let strip_err = decoder.scanline_output_complete().start().unwrap_err();
        assert!(strip_err.is_recoverable_eof(), "strip {scale:?}: {strip_err}");
    }
}

#[test]
fn single_sos_fixed_height_dnl_matches_packed() {
    let source = include_bytes!("../../../test-images/jpeg/2029.jpg");
    let eoi = source.windows(2).rposition(|b| b == [0xFF, 0xD9]).unwrap();
    let strict = DecoderOptions::default().set_strict_mode(true);

    // 1) Fixed-height DNL at end of single-SOS scan (right before EOI).
    for height in [477u16, 16u16] {
        let mut image = source.to_vec();
        image.splice(
            eoi..eoi,
            [0xFF, 0xDC, 0, 4, (height >> 8) as u8, height as u8],
        );
        parity(&image);
        for scale in [JpegScale::Full, JpegScale::Half] {
            let options = strict.jpeg_set_scale(scale);
            assert!(JpegDecoder::new_with_options(ZCursor::new(&image), options)
                .decode()
                .is_err());
            let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&image), options);
            let mut session = decoder.scanline_output_complete();
            let res = session.start().and_then(|_| session.finish());
            assert!(res.is_err());
        }
    }

    // 2) Mid-image fixed-height DNL after row 0 of a 2-MCU-row single-SOS RGB image:
    //    row 0 decodes normally, row 1 becomes neutral 128 in both Full and Half scales,
    //    while raw output still rejects UnexpectedDnl.
    let mut mid = vec![0xFF, 0xD8, 0xFF, 0xDB, 0, 67, 0];
    mid.extend_from_slice(&[1; 64]);
    mid.extend_from_slice(&[
        0xFF, 0xC0, 0, 17, 8, 0, 16, 0, 8, 3, b'R', 0x11, 0, b'G', 0x11, 0, b'B', 0x11, 0,
    ]);
    // DC table 0: `0` -> sym 0, `10` -> sym 6 (8 bits total); AC table 0: `0` -> EOB.
    mid.extend_from_slice(&[0xFF, 0xC4, 0, 21, 0x00, 1, 1]);
    mid.extend_from_slice(&[0; 14]);
    mid.extend_from_slice(&[0, 6]);
    mid.extend_from_slice(&[0xFF, 0xC4, 0, 20, 0x10, 1]);
    mid.extend_from_slice(&[0; 16]);
    mid.extend_from_slice(&[0xFF, 0xDA, 0, 12, 3, b'R', 0, b'G', 0, b'B', 0, 0, 63, 0]);
    // Row 0 (1 MCU = R, G, B): each block is DC sym 6 (+32 = `10` + `100000` = 8 bits) + AC EOB `0` (1 bit) = 9 bits.
    // 3 * 9 = 27 bits + 5 pad bits = 32 bits (4 bytes):
    // R: 1010_0000_0, G: 1010_0000_0, B: 1010_0000_0, pad: 11111
    // bits: 10100000 01010000 00101000 00011111 = [0xA0, 0x50, 0x28, 0x1F]
    mid.extend_from_slice(&[0xA0, 0x50, 0x28, 0x1F]);
    mid.extend_from_slice(&[0xFF, 0xDC, 0, 4, 0, 16]);
    mid.extend_from_slice(&[0xA0, 0x50, 0x28, 0x1F, 0xFF, 0xD9]);

    let full = JpegDecoder::new(ZCursor::new(&mid)).decode().unwrap();
    assert!(full[..8 * 8 * 3].iter().any(|&b| b != 128));
    assert!(full[8 * 8 * 3..].iter().all(|&b| b == 128));
    parity(&mid);

    // Raw output must still reject UnexpectedDnl.
    let mut raw_dec = JpegDecoder::new(ZCursor::new(&mid));
    raw_dec.decode_headers().unwrap();
    let mut raw = raw_dec.raw_output();
    let mut p0 = vec![0u8; 64];
    let mut p1 = vec![0u8; 64];
    let mut p2 = vec![0u8; 64];
    assert!(raw
        .decode_next_imcu_row(&mut [&mut p0, &mut p1, &mut p2], &[8, 8, 8])
        .is_err());
}

#[test]
fn missing_component_scans() {
    for source in [
        include_bytes!("../../../test-images/jpeg/non_interleaved_420_64x64.jpg").as_slice(),
        include_bytes!("../../../test-images/jpeg/progressive_420_webcodecs.jpg"),
    ] {
        let at = source
            .windows(2)
            .enumerate()
            .filter(|(_, b)| *b == [255, 218])
            .nth(1)
            .unwrap()
            .0;
        let mut image = source[..at].to_vec();
        image.extend([255, 217]);
        parity(&image);
        let options = DecoderOptions::default().set_strict_mode(true);
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&image), options);
        assert!(decoder
            .scanline_output_complete()
            .start()
            .unwrap_err()
            .to_string()
            .contains("Missing component"));
    }
}

fn progressive_reference(data: &[u8], options: DecoderOptions) -> (Vec<u8>, usize) {
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    let mut session = decoder.scanline_output_complete();
    assert_eq!(session.start().unwrap(), ScanlineStatus::Ready);
    let stride = session.output_row_bytes().unwrap();
    let height = session.output_height().unwrap();
    let mut pixels = vec![0; height * stride];
    while session.output_scanline() < height {
        let start = session.output_scanline() * stride;
        assert!(matches!(
            session
                .read_scanlines(&mut pixels[start..], stride)
                .unwrap(),
            ScanlineReadStatus::RowsProcessed { rows: 1.. }
        ));
    }
    assert_eq!(session.finish().unwrap(), ScanlineStatus::Complete);
    (pixels, stride)
}

const RESTART: &[u8] = include_bytes!("../../../test-images/jpeg/progressive_restart_420.jpg");
const GRAY: &[u8] = include_bytes!("../../../test-images/jpeg/down_sampled_grayscale_prog.jpg");

fn check_seeks(data: &[u8], options: DecoderOptions, vertical: usize) {
    let options = options.set_strict_mode(true);
    let (reference, stride) = progressive_reference(data, options);
    let height = reference.len() / stride;
    let mut index = JpegDecoder::new_with_options(ZCursor::new(data), options)
        .into_progressive_index(65536)
        .unwrap()
        .unwrap();
    assert_eq!(index.output_row_bytes(), stride);
    assert_eq!(index.dimensions().1, height);
    assert_eq!(index.eoi_offset(), None);
    assert_eq!(index.checkpoint_bytes(), 0);
    let base = index.retained_bytes();
    let side = options
        .jpeg_get_scale()
        .map_or(8, |s| 8 * s.numerator() / s.denominator());
    let boundary = side * vertical * 8;
    for (i, first) in [
        0,
        height - 1,
        boundary,
        boundary + 1,
        boundary - 1,
        boundary + 1,
        1,
        height / 2,
        height / 2,
        height - 1,
        0,
    ]
    .into_iter()
    .enumerate()
    {
        let first = first.min(height - 1);
        let end = if first == 0 { 1 } else { (first + 19).min(height) };
        let mut crop = vec![0; (end - first) * stride];
        index.read_rows(first, &mut crop).unwrap();
        assert!(
            crop == reference[first * stride..end * stride],
            "rows {first}..{end}, {options:?}"
        );
        if first == 0 {
            assert_eq!(index.eoi_offset(), None);
        }
        if end == height {
            assert_eq!(index.eoi_offset(), Some(data.len()));
            assert!(index.checkpoint_bytes() > 0);
        }
        if i % 2 == 1 {
            index.release_workspace();
            assert_eq!(index.retained_bytes(), base + index.checkpoint_bytes());
        }
    }
}

#[test]
fn progressive_seek_parity() {
    use zune_core::colorspace::ColorSpace;
    let mut changed = RESTART.to_vec();
    let at = changed
        .windows(2)
        .enumerate()
        .filter(|(_, b)| *b == [255, 218])
        .nth(1)
        .unwrap()
        .0;
    let mut dqt = vec![255, 219, 0, 67, 0];
    dqt.extend_from_slice(&[7; 64]);
    changed.splice(at..at, dqt);
    for (data, vertical, color) in [
        (changed.as_slice(), 2, ColorSpace::RGB),
        (RESTART, 2, ColorSpace::Luma),
        (
            include_bytes!("../../../test-images/jpeg/progressive_420_webcodecs.jpg"),
            2,
            ColorSpace::RGBA,
        ),
        (
            include_bytes!("../../../test-images/jpeg/progressive_444_65x67.jpg"),
            1,
            ColorSpace::RGB,
        ),
        (
            include_bytes!("../../../test-images/jpeg/progressive_422_65x67.jpg"),
            1,
            ColorSpace::RGB,
        ),
        (
            include_bytes!("images/progressive-cmyk.jpg"),
            1,
            ColorSpace::CMYK,
        ),
        (
            include_bytes!("images/progressive-ycck.jpg"),
            1,
            ColorSpace::RGB,
        ),
        (GRAY, 1, ColorSpace::Luma),
    ] {
        for scale in [
            JpegScale::Full,
            JpegScale::Half,
            JpegScale::Quarter,
            JpegScale::Eighth,
        ] {
            let options = DecoderOptions::default()
                .jpeg_set_out_colorspace(color)
                .jpeg_set_scale(scale);
            check_seeks(data, options, vertical);
        }
    }
}

#[test]
fn checkpoint_inside_restart_interval_and_eob_run() {
    // Repack the control's two intervals as six single-block rows each.
    // Strip eight ends inside a three-block EOB run in both AC scans.
    let mut data = include_bytes!("images/progressive-ac-control.jpg").to_vec();
    let sof = data.windows(2).position(|b| b == [255, 194]).unwrap();
    data[sof + 5..sof + 9].copy_from_slice(&[0, 96, 0, 8]);
    let dri = data.windows(2).position(|b| b == [255, 221]).unwrap();
    data[dri + 5] = 6;
    let restarts: Vec<_> = data
        .windows(2)
        .enumerate()
        .filter_map(|(i, b)| (b == [255, 208]).then_some(i))
        .collect();
    // Six zero DC codes, then two EOB runs (01 each) per AC interval.
    for (i, bits) in restarts.into_iter().zip([0x03, 0x5f, 0x5f]) {
        data[i - 1] = bits;
        data[i + 2] = bits;
    }
    check_seeks(&data, DecoderOptions::default(), 1);
}

#[test]
fn scaled_vertical_filter_crosses_checkpoint() {
    check_seeks(
        include_bytes!("../../../test-images/jpeg/benchmarks/speed_bench_prog_v_sampling.jpg"),
        DecoderOptions::default().jpeg_set_scale(JpegScale::Quarter),
        2,
    );
}

#[test]
fn cancelled_checkpoint_strip_is_replayed() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use zune_jpeg::{errors::DecodeErrors, NeverCancel};
    let options = DecoderOptions::default().set_strict_mode(true);
    let (reference, stride) = progressive_reference(RESTART, options);
    let mut index = JpegDecoder::new_with_options(ZCursor::new(RESTART), options)
        .into_progressive_index(65536)
        .unwrap()
        .unwrap();
    // Seven strips emitted 7 * 16 rows less the two delayed rows.
    let mut row = vec![0; stride];
    index.read_rows(109, &mut row).unwrap();
    let polls = AtomicUsize::new(0);
    index.set_cancel(move || polls.fetch_add(1, Ordering::Relaxed) >= 6);
    assert!(matches!(
        index.read_rows(110, &mut row),
        Err(DecodeErrors::Cancelled)
    ));
    assert_eq!(index.checkpoint_bytes(), 0);
    assert_eq!(index.eoi_offset(), None);
    index.set_cancel(NeverCancel);
    for y in [110, 255, 129] {
        index.read_rows(y, &mut row).unwrap();
        assert_eq!(row, reference[y * stride..(y + 1) * stride]);
        assert!(index.checkpoint_bytes() > 0);
    }
}

#[test]
fn strict_progressive_index_rechecks_cached_first_scan() {
    let mut data = RESTART.to_vec();
    let sos = data.windows(2).position(|b| b == [255, 218]).unwrap();
    // Refine a nonexistent DC scan but keep Al=1 for the later refinement.
    data[sos + 13] = 0x21;
    let mut decoder = JpegDecoder::new(ZCursor::new(data));
    decoder.decode_headers().unwrap();
    assert!(matches!(
        decoder.into_progressive_index(65536),
        Err(zune_jpeg::errors::DecodeErrors::SosError(_))
    ));
}

#[test]
fn progressive_index_rejects_invalid_huffman_selectors_before_reading_rows() {
    let second = GRAY
        .windows(2)
        .enumerate()
        .filter(|(_, b)| *b == [255, 218])
        .nth(1)
        .unwrap()
        .0;
    for cached in [false, true] {
        let open = |data| {
            let mut decoder = JpegDecoder::new(ZCursor::new(data));
            if cached {
                decoder.decode_headers().unwrap();
            }
            decoder.into_progressive_index(65536)
        };
        // Unused selectors must be in range but need no table definition.
        let mut unused = GRAY.to_vec();
        unused[138] = 0x03;
        unused[second + 6] = 0x30;
        let mut valid = open(unused).unwrap().unwrap();
        let mut row = vec![0; valid.output_row_bytes()];
        valid.read_rows(valid.dimensions().1 - 1, &mut row).unwrap();
        assert!(valid.checkpoint_bytes() > 0);
        assert_eq!(valid.eoi_offset(), Some(GRAY.len()));

        for offset in [138, second + 6] {
            assert_eq!(GRAY[offset], 0);
            for selector in [0x40, 0x04] {
                let mut damaged = GRAY.to_vec();
                damaged[offset] = selector;
                assert!(
                    matches!(
                        open(damaged),
                        Err(zune_jpeg::errors::DecodeErrors::SosError(_))
                    ),
                    "offset {offset}, selector {selector:#04x}, cached {cached}"
                );
            }
        }
    }
}

#[test]
fn skipped_progressive_trailers_preserve_pixels_metadata_and_extent() {
    fn open(data: &[u8]) -> JpegDecoder<ZCursor<&[u8]>> {
        let mut decoder = JpegDecoder::new(ZCursor::new(data));
        decoder.set_skip_indexed_trailer_metadata(true);
        decoder
    }

    let (reference, _) = progressive_reference(RESTART, DecoderOptions::default());
    let retained = |data: &[u8]| {
        let mut index = open(data).into_progressive_index(65536).unwrap().unwrap();
        let mut pixels = vec![0; reference.len()];
        index.read_rows(0, &mut pixels).unwrap();
        assert_eq!(pixels, reference);
        assert_eq!(index.eoi_offset(), Some(data.len()));
        index.release_workspace();
        index.retained_bytes()
    };
    let plain = retained(RESTART);
    let mut image = RESTART[..RESTART.len() - 2].to_vec();
    let mut icc = b"ICC_PROFILE\0\x01\x01".to_vec();
    icc.resize(48 * 1024, 0x5a);
    image.extend([255, 226]);
    image.extend(((icc.len() + 2) as u16).to_be_bytes());
    image.extend(icc);
    image.extend(b"\xff\xee\0\x07Adobe\xff\xd9");
    assert_eq!(retained(&image), plain);
    assert!(open(&image[..image.len() - 3])
        .into_progressive_index(65536)
        .is_err());
    assert!(open(&image).scanline_output_complete().start().is_err());
    assert!(JpegDecoder::new(ZCursor::new(&image))
        .into_progressive_index(65536)
        .is_err());

    let dht = RESTART.windows(2).rposition(|b| b == [255, 196]).unwrap();
    for at in [2, dht] {
        let mut with_exif = RESTART.to_vec();
        with_exif.splice(at..at, *b"\xff\xe1\0\x0cExif\0\0data");
        assert!(retained(&with_exif) > plain);
    }

    // The same APP14 before a later SOS must still be parsed.
    let last = RESTART.windows(2).rposition(|b| b == [255, 218]).unwrap();
    let mut between = RESTART.to_vec();
    between.splice(last..last, *b"\xff\xee\0\x07Adobe");
    assert!(open(&between).into_progressive_index(65536).is_err());

    let end = image.len() - 2;
    for segment in [&[255, 0xfe, 0, 1][..], &[255, 0xc4, 0, 3, 0]] {
        let mut broken = image[..end].to_vec();
        broken.extend(segment);
        broken.extend([255, 217]);
        assert!(open(&broken).into_progressive_index(65536).is_err());
    }
}

#[test]
fn damaged_strip_never_publishes_a_boundary_or_eoi() {
    assert!(
        JpegDecoder::new(ZCursor::new(&RESTART[..RESTART.len() - 2]))
            .into_progressive_index(65536)
            .is_err()
    );
    // Each restart interval in the final refinement scan covers one block row.
    // Break the second row in the eighth strip, after all earlier scans advanced.
    let mut damaged = RESTART.to_vec();
    let last = damaged.windows(2).rposition(|b| b == [255, 218]).unwrap();
    let rst = damaged[last..]
        .windows(2)
        .enumerate()
        .filter(|(_, b)| b[0] == 255 && (208..=215).contains(&b[1]))
        .nth(15)
        .unwrap()
        .0;
    damaged[last + rst + 1] ^= 1;
    let mut index = JpegDecoder::new(ZCursor::new(&damaged))
        .into_progressive_index(65536)
        .unwrap()
        .unwrap();
    let mut row = vec![0; index.output_row_bytes()];
    for _ in 0..2 {
        index.read_rows(109, &mut row).unwrap();
        assert_eq!(index.eoi_offset(), None);
        let err = index.read_rows(255, &mut row).unwrap_err();
        assert!(
            err.to_string().contains("Unexpected restart marker number"),
            "{err}"
        );
        assert_eq!(index.checkpoint_bytes(), 0);
        assert_eq!(index.eoi_offset(), None);
    }
}

#[test]
fn progressive_index_fractional_sampling_depends_on_output() {
    let data = include_bytes!("images/progressive-fractional-17x121.jpg");
    let mut decoder = JpegDecoder::new(ZCursor::new(data));
    assert!(!decoder.can_index_progressive().unwrap());

    let luma =
        DecoderOptions::default().jpeg_set_out_colorspace(zune_core::colorspace::ColorSpace::Luma);
    decoder.set_options(luma);
    assert!(decoder.can_index_progressive().unwrap());
    assert!(!decoder.can_checkpoint_progressive().unwrap());
    let mut index = decoder.into_progressive_index(0).unwrap().unwrap();
    let expected = JpegDecoder::new_with_options(ZCursor::new(data), luma)
        .decode()
        .unwrap();
    let mut pixels = vec![0; expected.len()];
    index.read_rows(0, &mut pixels).unwrap();
    assert_eq!(pixels, expected);
}

#[test]
fn unsupported_progressive_indexes() {
    let data = include_bytes!("images/progressive-fractional-17x121.jpg");
    let options = DecoderOptions::default().jpeg_set_scale(JpegScale::Half);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    assert!(!decoder.can_index_progressive().unwrap());
    assert_eq!(
        decoder.scanline_output_complete().start().unwrap(),
        ScanlineStatus::Ready
    );
    assert!(decoder.into_progressive_index(65536).unwrap().is_none());
    assert!(
        JpegDecoder::new(ZCursor::new(include_bytes!("images/optimized-24x16.jpg")))
            .into_progressive_index(65536)
            .unwrap()
            .is_none()
    );
    #[cfg(feature = "arith")]
    assert!(JpegDecoder::new(ZCursor::new(include_bytes!(
        "../../../test-images/jpeg/arith/prog-restart.jpg"
    )))
    .into_progressive_index(65536)
    .unwrap()
    .is_none());
}

#[test]
fn progressive_checkpoint_capacity_at_first_boundary() {
    // Four DC bit planes, one zero bit per block per scan. Grayscale uses
    // one block per strip even with the declared 2x2 sampling factors.
    let control = include_bytes!("images/progressive-dc-control.jpg");
    let dri = control.windows(2).position(|b| b == [255, 221]).unwrap();
    let sof = control.windows(2).position(|b| b == [255, 194]).unwrap();
    for height in [64, 65] {
        let mut data = control[..dri].to_vec();
        data[sof + 5..sof + 9].copy_from_slice(&[0, height, 0, 8]);
        data[sof + 11] = 0x22;
        for precision in [3, 0x32, 0x21, 0x10] {
            data.extend([255, 218, 0, 8, 1, 1, 0, 0, 0, precision, 0]);
            if height == 65 {
                data.push(0x7f);
            }
        }
        data.extend([255, 217]);
        let open = |budget| {
            let mut decoder = JpegDecoder::new(ZCursor::new(&data));
            assert_eq!(decoder.can_checkpoint_progressive().unwrap(), height == 65);
            decoder.into_progressive_index(budget).unwrap().unwrap()
        };
        let mut index = open(usize::MAX);
        assert_eq!(index.checkpoint_bytes(), 0);
        let capacity = index.max_checkpoint_bytes();
        assert_eq!(capacity > 0, height == 65);
        let mut row = vec![0; index.output_row_bytes()];
        index.read_rows(usize::from(height) - 1, &mut row).unwrap();
        assert_eq!(index.checkpoint_bytes(), capacity);
        if height == 65 {
            assert_eq!(open(capacity - 1).max_checkpoint_bytes(), 0);
            assert_eq!(open(capacity).max_checkpoint_bytes(), capacity);
        }
    }
}

fn gray_index(budget: usize) -> zune_jpeg::ProgressiveStripIndex<ZCursor<&'static [u8]>> {
    JpegDecoder::new(ZCursor::new(GRAY))
        .into_progressive_index(budget)
        .unwrap()
        .unwrap()
}

fn gray_checkpoint_bytes(row: &mut [u8]) -> usize {
    let mut probe = gray_index(usize::MAX);
    probe.read_rows(63, row).unwrap();
    let one = probe.checkpoint_bytes();
    assert!(one > 0);
    one
}

#[test]
fn borrowed_poll_cancels_cold_seek_and_rewind_before_thinned_checkpoint() {
    use core::cell::Cell;
    use zune_jpeg::errors::DecodeErrors;

    let options = DecoderOptions::default().set_strict_mode(true);
    let (reference, stride) = progressive_reference(GRAY, options);
    let mut row = vec![0; stride];
    let one = gray_checkpoint_bytes(&mut row);
    let mut index = gray_index(one);
    // The cold seek commits strip 8 before cancellation. Retrying to the
    // bottom moves the only slot to strip 64, so row 310 must replay from 0.
    for (target, saved) in [(674, 64), (310, 512)] {
        row.fill(0xcd);
        let polls = Cell::new(0);
        let cancel = || {
            polls.set(polls.get() + 1);
            polls.get() > 10
        };
        assert!(matches!(
            index.read_rows_with_poll(target, &mut row, &cancel),
            Err(DecodeErrors::Cancelled)
        ));
        assert!(row.iter().all(|&b| b == 0xcd));
        assert_eq!(index.eoi_offset(), None);
        assert_eq!(index.checkpoint_bytes(), one);

        // Reading at the saved boundary must take just one strip.
        polls.set(0);
        index.read_rows_with_poll(saved, &mut row, &cancel).unwrap();
        assert_eq!(polls.get(), 2);
        assert_eq!(row, reference[saved * stride..(saved + 1) * stride]);
        index
            .read_rows_with_poll(target, &mut row, &|| false)
            .unwrap();
        assert_eq!(row, reference[target * stride..(target + 1) * stride]);
    }
    index.set_cancel(|| true);
    assert!(matches!(
        index.read_rows_with_poll(0, &mut row, &|| false),
        Err(DecodeErrors::Cancelled)
    ));
}

#[test]
fn tight_budget_thins_old_boundaries_and_continues_recording() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    let options = DecoderOptions::default().set_strict_mode(true);
    let (reference, stride) = progressive_reference(GRAY, options);
    let mut row = vec![0; stride];
    let one = gray_checkpoint_bytes(&mut row);
    for slots in [0, 1, 2, 3] {
        let budget = slots * one + one / 2;
        let mut index = gray_index(budget);
        assert_eq!(index.max_checkpoint_bytes(), slots * one);
        let polls = Arc::new(AtomicUsize::new(0));
        let check = Arc::clone(&polls);
        index.set_cancel(move || {
            check.fetch_add(1, Ordering::Relaxed);
            false
        });
        // After 85 strips even a single slot must have moved on to strip 64.
        for y in [674, 0, 512, 310, 674] {
            index.release_workspace();
            polls.store(0, Ordering::Relaxed);
            index.read_rows(y, &mut row).unwrap();
            assert!(row == reference[y * stride..(y + 1) * stride]);
            assert_eq!(index.checkpoint_bytes(), slots * one);
            if y == 512 && slots > 0 {
                // Starting at strip 64 takes exactly the same work as strip zero.
                let restored = polls.load(Ordering::Relaxed);
                index.release_workspace();
                polls.store(0, Ordering::Relaxed);
                index.read_rows(0, &mut row).unwrap();
                assert_eq!(polls.load(Ordering::Relaxed), restored);
            }
        }
    }
}
