/*
 * Copyright (c) 2023.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::errors::DecodeErrors;
use zune_jpeg::{JpegDecoder, JpegScale, RawImcuRowStatus, ScanlineReadStatus};

#[test]
fn eof() {
    let mut decoder = JpegDecoder::new(ZCursor::new([0xff, 0xd8, 0xa4]));

    decoder.decode().unwrap_err();
}

#[test]
fn bad_ff_marker_size() {
    let mut decoder = JpegDecoder::new(ZCursor::new([0xff, 0xd8, 0xff, 0x00, 0x00, 0x00]));

    let _ = decoder.decode().unwrap_err();
}

#[test]
fn bad_number_of_scans() {
    let mut decoder = JpegDecoder::new(ZCursor::new([255, 216, 255, 218, 232, 197, 255]));

    // The input claims an SOS length of 59589 but only contains a handful of
    // bytes. With atomic marker parsing the truncation surfaces first as
    // `ExhaustedData`; without more bytes the decode cannot complete. We
    // accept either the original `SosError` message (if the parser ever
    // gets to see a complete-but-malformed body) or a recoverable EOF path.
    let err = decoder.decode().unwrap_err();
    assert!(
        err.is_recoverable_eof()
            || matches!(err, zune_jpeg::errors::DecodeErrors::SosError(_)),
        "unexpected error variant: {err:?}"
    );
}

#[test]
fn huffman_length_subtraction_overflow() {
    let mut decoder = JpegDecoder::new(ZCursor::new([255, 216, 255, 196, 0, 0]));

    // A length field below 2 is a hard marker-format error.
    let err = decoder.decode().unwrap_err();
    assert!(
        matches!(
            err,
            zune_jpeg::errors::DecodeErrors::FormatStatic(_)
                | zune_jpeg::errors::DecodeErrors::Format(_)
        ),
        "unexpected error variant: {err:?}"
    );
}

#[test]
fn index_oob() {
    let mut decoder = JpegDecoder::new(ZCursor::new([255, 216, 255, 218, 0, 8, 1, 0, 8, 1]));

    let _ = decoder.decode().unwrap_err();
}

#[test]
fn mul_with_overflow() {
    let mut decoder = JpegDecoder::new(ZCursor::new([
        255, 216, 255, 192, 255, 1, 8, 9, 119, 48, 255, 192
    ]));

    // SOF with claimed length 65281 in a 12-byte input is simultaneously
    // truncated and malformed. With atomic marker parsing the truncation
    // surfaces first as `ExhaustedData`; without more bytes the decode
    // cannot complete. The original message "Length of start of frame
    // differs from expected ..." is no longer reachable (the body cannot
    // be read at all), but any hard failure is acceptable.
    let err = decoder.decode().unwrap_err();
    assert!(
        err.is_recoverable_eof()
            || matches!(err, zune_jpeg::errors::DecodeErrors::SofError(_)),
        "unexpected error variant: {err:?}"
    );
}

#[test]
fn baseline_scan_count_is_limited() {
    // Each baseline scan walks the whole image, so a few bytes per extra scan cost a
    // full-image pass each. Like progressive images, baseline images may have at
    // most `max_scans` scans.
    let data = include_bytes!("../../../test-images/jpeg/tiny_non_interleaved_444.jpg");
    let limit = zune_core::options::DecoderOptions::default().jpeg_get_max_scans();
    let mut many = data[..data.len() - 2].to_vec();
    for _ in 0..limit {
        // SOS for component 1 with tables 0/0, then four bytes of entropy data
        many.extend([0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00]);
        many.extend([0x12, 0x34, 0x56, 0x78]);
    }
    many.extend([0xff, 0xd9]);

    JpegDecoder::new(ZCursor::new(data.as_slice()))
        .decode()
        .unwrap();
    let err = JpegDecoder::new(ZCursor::new(many)).decode().unwrap_err();
    assert!(
        matches!(&err, zune_jpeg::errors::DecodeErrors::Format(m) if m.contains("Too many scans")),
        "unexpected error: {err:?}"
    );
}

/// Sampling factors (H, V) of a frame's components, whose ids are 1, 2 and so on.
type Sampling = &'static [(u8, u8)];

/// A baseline frame of one MCU whose components have the sampling factors `sampling`,
/// coded in `scans`, each a list of component ids. Every block is DC 0 and EOB, one `0`
/// bit each.
fn one_mcu(sampling: Sampling, scans: &[&[u8]]) -> Vec<u8> {
    let h_max = sampling.iter().map(|&(h, _)| h).max().unwrap();
    let v_max = sampling.iter().map(|&(_, v)| v).max().unwrap();
    let components = sampling.len() as u8;
    let mut data = vec![0xff, 0xd8, 0xff, 0xdb, 0x00, 0x43, 0x00];
    data.extend([0x10; 64]);
    data.extend([0xff, 0xc0, 0x00, 8 + 3 * components, 0x08]);
    data.extend([0x00, 8 * v_max, 0x00, 8 * h_max, components]);
    for (id, &(h, v)) in (1..).zip(sampling) {
        data.extend([id, (h << 4) | v, 0x00]);
    }
    // DC table: size 0, code `0`; AC table: EOB, code `0`
    for class in [0x00, 0x10] {
        data.extend([0xff, 0xc4, 0x00, 0x14, class, 0x01]);
        data.extend([0x00; 16]);
    }
    for ids in scans {
        let n = ids.len() as u8;
        data.extend([0xff, 0xda, 0x00, 6 + 2 * n, n]);
        let mut bits = Bits::new();
        for &id in *ids {
            data.extend([id, 0x00]);
            let (h, v) = sampling[usize::from(id) - 1];
            for _ in 0..h * v {
                bits.put(0, 2);
            }
        }
        data.extend([0x00, 0x3f, 0x00]);
        data.extend(bits.finish());
    }
    data.extend([0xff, 0xd9]);
    data
}

#[test]
fn strict_mode_rejects_scan_layouts_outside_the_standard() {
    // ITU-T T.81 B.2.3: a scan lists its components in the order of the frame header, and
    // an interleaved scan has at most ten blocks in an MCU. libjpeg-turbo refuses the
    // second kind of scan and most of the first. Strict mode rejects them all, and
    // lenient mode still decodes them.
    const YCC: Sampling = &[(1, 1), (1, 1), (1, 1)];
    const TEN_BLOCKS: Sampling = &[(4, 2), (1, 1), (1, 1)];
    const ELEVEN_BLOCKS: Sampling = &[(4, 2), (2, 1), (1, 1)];
    let legal: &[(Sampling, &[&[u8]])] = &[
        (YCC, &[&[1, 2, 3]]),
        (YCC, &[&[1], &[2, 3]]),
        // scans may come in any order
        (YCC, &[&[3], &[2], &[1]]),
        (TEN_BLOCKS, &[&[1, 2, 3]]),
        // only the components of the scan count
        (ELEVEN_BLOCKS, &[&[1], &[2, 3]])
    ];
    let illegal: &[(&str, Sampling, &[&[u8]])] = &[
        ("out of frame order", YCC, &[&[2, 1, 3]]),
        ("out of frame order", YCC, &[&[1], &[3, 2]]),
        ("11 blocks in an MCU", ELEVEN_BLOCKS, &[&[1, 2, 3]])
    ];
    let decode = |data: &[u8], strict: bool| {
        let options = DecoderOptions::default().set_strict_mode(strict);
        JpegDecoder::new_with_options(ZCursor::new(data), options).decode()
    };
    let mut failures = vec![];
    for &(sampling, scans) in legal {
        if let Err(e) = decode(&one_mcu(sampling, scans), true) {
            failures.push(format!("{sampling:?} {scans:?}: strict: {e:?}"));
        }
    }
    for &(reason, sampling, scans) in illegal {
        let data = one_mcu(sampling, scans);
        if let Err(e) = decode(&data, false) {
            failures.push(format!("{sampling:?} {scans:?}: lenient: {e:?}"));
        }
        match decode(&data, true) {
            Err(DecodeErrors::SosError(m)) if m.contains(reason) => {}
            Err(e) => failures.push(format!("{sampling:?} {scans:?}: strict: {e:?}")),
            Ok(_) => failures.push(format!("{sampling:?} {scans:?}: strict: accepted"))
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// Entropy-coded data writer: most significant bit first, 0xFF bytes stuffed, the last
/// byte padded with 1 bits.
struct Bits {
    out: Vec<u8>,
    acc: u8,
    n:   u8
}

impl Bits {
    fn new() -> Self {
        Bits {
            out: vec![],
            acc: 0,
            n:   0
        }
    }

    fn put(&mut self, value: u32, len: u8) {
        for i in (0..len).rev() {
            self.acc = (self.acc << 1) | ((value >> i) & 1) as u8;
            self.n += 1;
            if self.n == 8 {
                self.out.push(self.acc);
                if self.acc == 0xff {
                    self.out.push(0x00);
                }
                self.acc = 0;
                self.n = 0;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        while self.n != 0 {
            self.put(1, 1);
        }
        self.out
    }
}

/// AC symbols of the test table in code order; each code is its index in `code_len` bits.
const EOB: u32 = 0;
const LAST: u32 = 1;
const RUN_11: u32 = 2;
const ZRL: u32 = 3;

#[derive(Clone, Copy, Debug)]
enum Layout {
    /// SOF0, one component.
    Baseline,
    /// SOF0, three components decoded to Luma, with the overrun in Cb, whose blocks are
    /// skipped rather than decoded.
    BaselineSkipped,
    /// SOF2, one component: a DC scan, then an AC scan (Ss 1, Se 63).
    Progressive
}

/// Blocks per row of the test image. The bad block is the first; the ones after it keep
/// the decoder away from the end of the input when it fails, where an error is reported
/// as `ExhaustedData` so that incremental decoding can retry.
const BLOCKS: u16 = 32;

/// A (8 * BLOCKS)x8 JPEG whose first block has AC data three ZRLs (to zig-zag 49), run 11
/// with +1 (at 60), then `last_run_and_size` with +1: with 0x91 (run 9) that run ends at
/// 70, past the end of the block; with 0x21 (run 2) at 63. Every other block is DC 0 and
/// EOB. The AC codes are `code_len` bits: 12-bit codes are decoded on the slow path,
/// 3-bit codes through the fast lookup table.
fn ac_run_past_end(layout: Layout, code_len: u8, last_run_and_size: u8) -> Vec<u8> {
    let components: u8 = if matches!(layout, Layout::BaselineSkipped) { 3 } else { 1 };
    let overrun_id = if components == 3 { 2 } else { 1 };
    let mut data = vec![0xff, 0xd8, 0xff, 0xdb, 0x00, 0x43, 0x00];
    data.extend([0x10; 64]);
    let sof = if matches!(layout, Layout::Progressive) { 0xc2 } else { 0xc0 };
    let [w_hi, w_lo] = (8 * BLOCKS).to_be_bytes();
    data.extend([
        0xff,
        sof,
        0x00,
        8 + 3 * components,
        0x08,
        0x00,
        0x08,
        w_hi,
        w_lo,
        components
    ]);
    for id in 1..=components {
        data.extend([id, 0x11, 0x00]);
    }
    // DC table: one symbol (size 0), code `0`
    data.extend([0xff, 0xc4, 0x00, 0x14, 0x00, 0x01]);
    data.extend([0x00; 16]);
    // AC table: EOB, the last run/size, run 11 size 1 and ZRL, each `code_len` bits
    let mut counts = [0u8; 16];
    counts[usize::from(code_len) - 1] = 4;
    data.extend([0xff, 0xc4, 0x00, 0x17, 0x10]);
    data.extend(counts);
    data.extend([0x00, last_run_and_size, 0xb1, 0xf0]);

    let ac = |bits: &mut Bits, symbol: u32| bits.put(symbol, code_len);
    let overrun = |bits: &mut Bits| {
        for _ in 0..3 {
            ac(bits, ZRL);
        }
        ac(bits, RUN_11);
        bits.put(1, 1);
        ac(bits, LAST);
        bits.put(1, 1);
    };
    let sos = |data: &mut Vec<u8>, ids: &[u8], ss: u8, se: u8| {
        let n = ids.len() as u8;
        data.extend([0xff, 0xda, 0x00, 6 + 2 * n, n]);
        for &id in ids {
            data.extend([id, 0x00]);
        }
        data.extend([ss, se, 0x00]);
    };
    let mut bits = Bits::new();
    match layout {
        Layout::Baseline | Layout::BaselineSkipped => {
            let ids: Vec<u8> = (1..=components).collect();
            sos(&mut data, &ids, 0, 63);
            for block in 0..BLOCKS {
                for &id in &ids {
                    bits.put(0, 1); // DC 0
                    if block == 0 && id == overrun_id {
                        overrun(&mut bits);
                    } else {
                        ac(&mut bits, EOB);
                    }
                }
            }
        }
        Layout::Progressive => {
            sos(&mut data, &[1], 0, 0);
            let mut dc = Bits::new();
            for _ in 0..BLOCKS {
                dc.put(0, 1); // DC 0
            }
            data.extend(dc.finish());
            sos(&mut data, &[1], 1, 63);
            overrun(&mut bits);
            for _ in 1..BLOCKS {
                ac(&mut bits, EOB);
            }
        }
    }
    data.extend(bits.finish());
    data.extend([0xff, 0xd9]);
    data
}

fn decode_luma(data: &[u8], strict: bool) -> Result<Vec<u8>, DecodeErrors> {
    let options = DecoderOptions::default()
        .set_strict_mode(strict)
        .jpeg_set_out_colorspace(ColorSpace::Luma);
    JpegDecoder::new_with_options(ZCursor::new(data), options).decode()
}

#[test]
fn ac_run_past_end_of_block() {
    // A run past the last coefficient is malformed. Lenient decoding puts the coefficient
    // on the last position, as libjpeg-turbo does, instead of wrapping it onto the DC, so
    // the stream decodes like the one whose run ends exactly at 63; strict decoding
    // rejects it. The same must hold on the slow and fast AC paths, when the component is
    // skipped, and in a progressive AC scan.
    let mut failures = vec![];
    for layout in [
        Layout::Baseline,
        Layout::BaselineSkipped,
        Layout::Progressive
    ] {
        for code_len in [12, 3] {
            let case = format!("{layout:?}, {code_len}-bit AC codes");
            let past = ac_run_past_end(layout, code_len, 0x91);
            let at_end = ac_run_past_end(layout, code_len, 0x21);
            if !matches!(layout, Layout::Progressive) {
                let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::Luma);
                let result = JpegDecoder::new_with_options(ZCursor::new(&past), options).into_indexed();
                assert!(matches!(result, Err(DecodeErrors::FormatStatic(m)) if m.contains("past the end")), "{case}");
            }
            match (decode_luma(&past, false), decode_luma(&at_end, false)) {
                (Ok(a), Ok(b)) if a == b => {}
                (Ok(_), Ok(_)) => failures.push(format!("{case}: lenient: pixels differ")),
                (a, b) => failures.push(format!("{case}: lenient: {:?} / {:?}", a.err(), b.err()))
            }
            if let Err(e) = decode_luma(&at_end, true) {
                failures.push(format!(
                    "{case}: strict rejected a run that ends at 63: {e:?}"
                ));
            }
            match decode_luma(&past, true) {
                Err(DecodeErrors::FormatStatic(m)) if m.contains("past the end") => {}
                Err(e) => failures.push(format!("{case}: strict: {e:?}")),
                Ok(_) => failures.push(format!("{case}: strict: accepted"))
            }
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// Each scan's entropy-coded data, from after its header to the marker that ends it;
/// restart markers belong to the data.
fn scan_data(data: &[u8]) -> Vec<core::ops::Range<usize>> {
    let (mut scans, mut at) = (vec![], 2);
    while at + 4 <= data.len() && data[at] == 0xff {
        let length = usize::from(u16::from_be_bytes([data[at + 2], data[at + 3]]));
        match data[at + 1] {
            0xd9 => break,
            0xda => {
                let start = at + 2 + length;
                at = start;
                let ends_data = |m: u8| m != 0 && !(0xd0..=0xd7).contains(&m);
                while !(data[at] == 0xff && ends_data(data[at + 1])) {
                    at += 1;
                }
                scans.push(start..at);
            }
            _ => at += 2 + length
        }
    }
    scans
}

fn strict_raw_rows(data: &[u8]) -> Result<RawImcuRowStatus, DecodeErrors> {
    raw_rows(&mut strict_decoder(data))
}

fn raw_rows(decoder: &mut JpegDecoder<ZCursor<&[u8]>>) -> Result<RawImcuRowStatus, DecodeErrors> {
    decoder.decode_headers()?;
    let mut raw = decoder.raw_output();
    let count = raw.num_components().unwrap();
    let layout = raw.layout().unwrap();
    let strides: Vec<usize> = layout[..count].iter().map(|plane| plane.stride).collect();
    let mut rows: Vec<Vec<u8>> = layout[..count]
        .iter()
        .map(|plane| vec![0; plane.stride * plane.vertical_sampling_factor * 8])
        .collect();
    loop {
        let mut planes: Vec<&mut [u8]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        match raw.decode_next_imcu_row(&mut planes, &strides) {
            Ok(RawImcuRowStatus::RowReady { .. }) => {}
            terminal => return terminal
        }
    }
}

#[test]
fn scan_cut_short_by_eoi() {
    // A scan cut and closed with EOI decodes leniently, the rest of it read as zero
    // bits as libjpeg-turbo does; strict decoding rejects it, in baseline and
    // progressive scans (successive approximation included), with and without restart
    // intervals, through `decode` and the raw row API.
    let images: &[(&str, &[u8])] = &[
        ("baseline", include_bytes!("../../../test-images/jpeg/fancy_narrow_420_4x67.jpg")),
        ("baseline with restarts", include_bytes!("../../../test-images/jpeg/restart_cross_row_128x128.jpg")),
        ("progressive", include_bytes!("../../../test-images/jpeg/progressive_440_65x65.jpg")),
        ("progressive with restarts", include_bytes!("../../../test-images/jpeg/progressive_restart_420.jpg")),
    ];
    let decode = |data: &[u8], strict: bool| {
        let options = DecoderOptions::default().set_strict_mode(strict);
        JpegDecoder::new_with_options(ZCursor::new(data), options).decode()
    };
    let mut failures = vec![];
    for &(name, data) in images {
        if let Err(e) = decode(data, true) {
            failures.push(format!("{name}: whole: strict: {e:?}"));
        }
        if !matches!(strict_raw_rows(data), Ok(RawImcuRowStatus::Complete)) {
            failures.push(format!("{name}: whole: strict raw rows failed"));
        }
        for (k, scan) in scan_data(data).into_iter().enumerate() {
            let middle = scan.start + scan.len() / 2;
            for mut cut in [scan.start + 1, middle, scan.end - 1] {
                while data[cut - 1] == 0xff {
                    cut -= 1;
                }
                let case = format!("{name}: scan {k} cut at {cut}");
                let mut broken = data[..cut].to_vec();
                broken.extend([0xff, 0xd9]);
                if let Err(e) = decode(&broken, false) {
                    failures.push(format!("{case}: lenient: {e:?}"));
                }
                if !matches!(decode(&broken, true), Err(e) if !e.is_recoverable_eof()) {
                    failures.push(format!("{case}: strict: expected terminal error"));
                }
                if !matches!(strict_raw_rows(&broken), Err(e) if !e.is_recoverable_eof()) {
                    failures.push(format!("{case}: strict raw rows: expected terminal error"));
                }
                if name.starts_with("progressive")
                    && !matches!(strict_raw_rows(&data[..cut]), Ok(RawImcuRowStatus::NeedMoreInput))
                {
                    failures.push(format!("{case}: truncated raw rows: expected more input"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

fn assert_strict_completion(data: &[u8], complete: bool) {
    let mut decoder = strict_decoder(data);
    let packed = decoder.decode();
    let raw = strict_raw_rows(data);
    if complete {
        packed.unwrap();
        assert_eq!(raw.unwrap(), RawImcuRowStatus::Complete);
    } else {
        assert_eq!(decoder.eoi_offset(), None);
        assert!(matches!(packed, Err(DecodeErrors::FormatStatic(_))), "{:?}", packed.err());
        assert!(matches!(raw, Err(DecodeErrors::FormatStatic(_))), "{raw:?}");
    }
}

fn strict_decoder(data: &[u8]) -> JpegDecoder<ZCursor<&[u8]>> {
    JpegDecoder::new_with_options(
        ZCursor::new(data),
        DecoderOptions::default().set_strict_mode(true),
    )
}

fn strict_scanlines(data: &[u8]) -> Result<(), DecodeErrors> {
    complete_scanlines(&mut strict_decoder(data))
}

fn complete_scanlines(decoder: &mut JpegDecoder<ZCursor<&[u8]>>) -> Result<(), DecodeErrors> {
    let mut lines = decoder.scanline_output_complete();
    lines.start()?;
    assert_eq!(lines.finish()?, zune_jpeg::ScanlineStatus::Complete);
    Ok(())
}

#[test]
fn strict_markers_after_metadata_require_immediate_framing() {
    for data in [
        one_mcu(&[(1, 1); 3], &[&[1], &[2], &[3]]),
        progression(3, &[(&[1, 2, 3], 0, 0, 0, 0), (&[1], 1, 63, 0, 0)]),
    ] {
        for scan in scan_data(&data) {
            for gap in [
                &[0xff, 0xff][..],
                &[0xde, 0xad, 0xbe, 0xef],
                &[0xff, 0],
                &[0xff, 0xd0],
            ] {
                let mut image = data.clone();
                let comment = [0xff, 0xfe, 0, 2];
                image.splice(
                    scan.end..scan.end,
                    comment.into_iter().chain(gap.iter().copied()),
                );
                let valid = gap == [0xff, 0xff];
                assert_eq!(
                    strict_decoder(&image).decode().is_ok(),
                    valid,
                    "{scan:?} {gap:?}"
                );
                assert_eq!(strict_scanlines(&image).is_ok(), valid, "{scan:?} {gap:?}");
                if gap == [0xff, 0xd0] && data[scan.end..].starts_with(&[0xff, 0xda]) {
                    assert!(strict_raw_rows(&image).is_err());
                    let make = || JpegDecoder::new(ZCursor::new(image.as_slice()));
                    let mut packed = make();
                    assert_eq!(packed.decode().unwrap(), strict_decoder(&data).decode().unwrap());
                    assert_eq!(packed.eoi_offset(), Some(image.len()));
                    let mut raw = make();
                    assert_eq!(raw_rows(&mut raw).unwrap(), RawImcuRowStatus::Complete);
                    assert_eq!(raw.eoi_offset(), Some(image.len()));
                    let mut lines = make();
                    complete_scanlines(&mut lines).unwrap();
                    assert_eq!(lines.eoi_offset(), Some(image.len()));
                }
            }
        }
    }
}

/// Four MCUs in a 16x16 4:4:4 frame. Each scan uses the one-bit zero codes
/// from the frame builders, with padding at each interval boundary.
fn four_mcus(mut image: Vec<u8>, bits_per_mcu: &[u8], interval: u8) -> Vec<u8> {
    let sof = image
        .windows(2)
        .position(|m| matches!(m, [255, 192 | 194]))
        .unwrap();
    image[sof + 5..sof + 9].copy_from_slice(&[0, 16, 0, 16]);
    let scans = scan_data(&image);
    assert_eq!(scans.len(), bits_per_mcu.len());
    for (scan, &width) in scans.into_iter().zip(bits_per_mcu).rev() {
        let mut bits = Bits::new();
        bits.put(0, width * if interval == 0 { 4 } else { interval });
        let mut data = bits.finish();
        if interval == 2 {
            data.extend([0xff, 0xd0]);
            data.extend_from_within(..data.len() - 2);
        }
        image.splice(scan, data);
    }
    if interval != 0 {
        let sos = image.windows(2).position(|m| m == [255, 218]).unwrap();
        image.splice(sos..sos, [0xff, 0xdd, 0, 4, 0, interval]);
    }
    image
}

#[test]
fn strict_restart_only_between_intervals() {
    for (interval, trailing) in [(2, 0xd1), (4, 0xd0)] {
        for image in [
            four_mcus(one_mcu(&[(1, 1); 3], &[&[1, 2, 3]]), &[6], interval),
            four_mcus(
                one_mcu(&[(1, 1); 3], &[&[1], &[2], &[3]]),
                &[2; 3],
                interval,
            ),
            four_mcus(
                progression(3, &[(&[1, 2, 3], 0, 0, 0, 0), (&[1], 1, 63, 0, 0)]),
                &[3, 1],
                interval,
            ),
        ] {
            assert_strict_completion(&image, true);
            strict_scanlines(&image).unwrap();
            let indexed = scan_data(&image).len() == 1;
            assert_eq!(
                strict_decoder(&image).into_indexed().unwrap().is_some(),
                indexed
            );
            assert_eq!(
                strict_decoder(&image)
                    .into_lazy_indexed()
                    .unwrap()
                    .is_some(),
                indexed
            );
            for scan in scan_data(&image) {
                let mut bad = image.clone();
                bad.splice(scan.end..scan.end, [0xff, trailing]);
                assert!(strict_decoder(&bad).decode().is_err());
                let raw = strict_raw_rows(&bad);
                assert!(
                    raw.is_err(),
                    "interval={interval} scan={scan:?} indexed={indexed} {raw:?}"
                );
                assert!(strict_scanlines(&bad).is_err());
                if indexed {
                    assert!(strict_decoder(&bad).into_indexed().is_err());
                    assert!(strict_decoder(&bad).into_lazy_indexed().is_err());
                }
            }
        }
    }
}

fn grayscale_restart_scan(height: u8, interval: u8, entropy: &[u8]) -> Vec<u8> {
    let mut image = one_mcu(&[(1, 1)], &[&[1]]);
    let sof = image.windows(2).position(|m| m == [0xff, 0xc0]).unwrap();
    image[sof + 6] = height;
    image.splice(scan_data(&image).pop().unwrap(), entropy.iter().copied());
    let sos = image.windows(2).position(|m| m == [0xff, 0xda]).unwrap();
    image.splice(sos..sos, [0xff, 0xdd, 0, 4, 0, interval]);
    image
}

#[test]
fn strict_dnl_restart_after_buffered_rows() {
    let fixed = grayscale_restart_scan(16, 2, &[0x0f]);
    let expected = strict_decoder(&fixed).decode().unwrap();
    let image = grayscale_restart_scan(0, 2, &[0x0f, 0xff, 0xdc, 0, 4, 0, 16]);
    for limit in [16, 24] {
        let options = DecoderOptions::default().set_strict_mode(true).set_max_height(limit);
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&image), options);
        assert_eq!(decoder.decode().unwrap(), expected, "max_height={limit}");
        assert_eq!(decoder.eoi_offset(), Some(image.len()));
    }

    // Three rows buffered before DNL, with no RST0 after the second.
    let missing = grayscale_restart_scan(0, 2, &[0x03, 0xff, 0xdc, 0, 4, 0, 24]);
    let options = DecoderOptions::default().set_strict_mode(true).set_max_height(24);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&missing), options);
    assert!(matches!(decoder.decode(), Err(DecodeErrors::FormatStatic("Missing restart marker"))));
}

#[test]
fn strict_dnl_no_trailing_restart_at_height_limit() {
    let options = DecoderOptions::default().set_strict_mode(true).set_max_height(8);
    let image = grayscale_restart_scan(0, 1, &[0x3f, 0xff, 0xdc, 0, 4, 0, 8]);
    JpegDecoder::new_with_options(ZCursor::new(&image), options).decode().unwrap();
    let trailing = grayscale_restart_scan(0, 1, &[0x3f, 0xff, 0xd0, 0xff, 0xdc, 0, 4, 0, 8]);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&trailing), options);
    assert!(decoder.decode().is_err());
    assert_eq!(decoder.eoi_offset(), None);
}

#[test]
fn strict_fixed_height_dnl_outside_entropy_lookahead() {
    for multi in [false, true] {
        let mut image = if multi {
            four_mcus(one_mcu(&[(1, 1); 3], &[&[1], &[2], &[3]]), &[2; 3], 0)
        } else {
            four_mcus(one_mcu(&[(1, 1); 3], &[&[1, 2, 3]]), &[6], 0)
        };
        // Redefine DC zero to take five bits for the four-block scan, one
        // for the twelve-block scan. Both reach the final AC code at bit 32.
        let sos = image.windows(2).rposition(|m| m == [255, 218]).unwrap();
        let mut tables = vec![255, 196, 0, 20, 0];
        let mut dc = [0; 16];
        dc[if multi { 4 } else { 0 }] = 1;
        tables.extend(dc);
        tables.extend([0, 255, 196, 0, 22, 0x10, 1, 0, 1]);
        tables.extend([0; 12]);
        tables.extend([1, 0, 0xf0, 0xea]);
        image.splice(sos..sos, tables);
        let scan = scan_data(&image).pop().unwrap();
        let mut bits = Bits::new();
        bits.put(0, 23);
        bits.put(0b100_100_100, 9); // three ZRLs
        bits.put(0xa000, 16); // run 14 reaches coefficient 63
        bits.put(512, 10);
        image.splice(scan, bits.finish());
        strict_decoder(&image).decode().unwrap();
        strict_scanlines(&image).unwrap();
        assert_eq!(
            strict_decoder(&image).into_indexed().unwrap().is_some(),
            !multi
        );
        let eoi = image.len() - 2;
        image.splice(eoi..eoi, [255, 220, 0, 4, 0, 16]);
        assert!(strict_decoder(&image).decode().is_err(), "multi={multi}");
        assert!(strict_scanlines(&image).is_err());
        if !multi {
            assert!(strict_decoder(&image).into_indexed().is_err());
        }
    }
}

#[test]
fn strict_progressive_scanlines_suspend_only_before_the_marker() {
    let data = progression(1, &[(&[1], 0, 0, 0, 0)]);
    let entropy = scan_data(&data)[0].clone();
    let mut input = data[..entropy.start + 1].to_vec();
    let options = DecoderOptions::default().set_strict_mode(true);
    for closed in [false, true] {
        if closed {
            input.extend([0xff, 0xd9]);
        }
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&input), options);
        let mut scanlines = decoder.scanline_output();
        scanlines.start().unwrap();
        let result = scanlines.skip_scanlines(1);
        if closed {
            assert!(matches!(result, Err(e) if !e.is_recoverable_eof()));
        } else {
            assert_eq!(result.unwrap(), ScanlineReadStatus::NeedMoreInput);
        }
    }
}

#[test]
fn strict_completion_requires_every_component() {
    let sampling: Sampling = &[(1, 1); 3];
    for (complete, ids) in [(false, &[1, 2][..]), (true, &[1, 2, 3][..])] {
        let scans: Vec<_> = ids.iter().map(core::slice::from_ref).collect();
        assert_strict_completion(&one_mcu(sampling, &scans), complete);
        assert_strict_completion(&progression(3, &[(ids, 0, 0, 0, 0)]), complete);
    }
}

#[test]
fn strict_completion_checks_the_last_mcu_of_each_scan() {
    // Four two-bit blocks fill one byte. In the restart case the interval
    // ends at EOI. In the multi-scan case the next SOS follows the byte.
    for restart in [false, true] {
        let mut data = if restart {
            one_mcu(&[(1, 1)], &[&[1]])
        } else {
            one_mcu(&[(1, 1); 3], &[&[1], &[2], &[3]])
        };
        for range in scan_data(&data) {
            data[range.start] = 0;
        }
        if restart {
            let sos = data.windows(2).position(|m| m == [0xff, 0xda]).unwrap();
            data.splice(sos..sos, [0xff, 0xdd, 0, 4, 0, 4]);
        }
        let sof = data.windows(2).position(|m| m == [0xff, 0xc0]).unwrap();
        for width in [32, 40] {
            data[sof + 8] = width;
            assert_strict_completion(&data, width == 32);
        }
    }
}

/// A scan of a progressive frame: component ids, Ss, Se, Ah, Al.
type Scan = (&'static [u8], u8, u8, u8, u8);

/// A progressive (8 * BLOCKS)x8 frame of `components` components, ids 1, 2 and so on,
/// coded in `scans`. Every coefficient is zero, so a scan codes each block in one `0` bit:
/// a DC difference of 0, a refinement bit of 0 or an EOB.
fn progression(components: u8, scans: &[Scan]) -> Vec<u8> {
    let mut data = vec![0xff, 0xd8, 0xff, 0xdb, 0x00, 0x43, 0x00];
    data.extend([0x10; 64]);
    let [w_hi, w_lo] = (8 * BLOCKS).to_be_bytes();
    data.extend([
        0xff,
        0xc2,
        0x00,
        8 + 3 * components,
        0x08,
        0x00,
        0x08,
        w_hi,
        w_lo,
        components
    ]);
    for id in 1..=components {
        data.extend([id, 0x11, 0x00]);
    }
    // DC table: size 0, code `0`; AC table: EOB, code `0`
    for class in [0x00, 0x10] {
        data.extend([0xff, 0xc4, 0x00, 0x14, class, 0x01]);
        data.extend([0x00; 16]);
    }
    for &(ids, ss, se, ah, al) in scans {
        let n = ids.len() as u8;
        data.extend([0xff, 0xda, 0x00, 6 + 2 * n, n]);
        for &id in ids {
            data.extend([id, 0x00]);
        }
        data.extend([ss, se, (ah << 4) | al]);
        let mut bits = Bits::new();
        for _ in 0..usize::from(BLOCKS) * ids.len() {
            bits.put(0, 1);
        }
        data.extend(bits.finish());
    }
    data.extend([0xff, 0xd9]);
    data
}

#[test]
fn strict_mode_rejects_scans_out_of_progression() {
    // ITU-T T.81 G.1.1.1 and B.2.3: a DC scan codes only DC; an AC scan codes one
    // component, with Ss <= Se, after that component's first DC scan; a band's first scan
    // has Ah 0, and every later scan of it has the previous Al as Ah and lowers Al by one.
    // libjpeg-turbo refuses the first three kinds of scan below and decodes the others with
    // a warning, which its strict mode makes an error. Strict mode rejects them all, and
    // lenient mode still decodes them.
    const Y: &[u8] = &[1];
    const YCC: &[u8] = &[1, 2, 3];
    #[rustfmt::skip]
    let legal: &[(u8, &[Scan])] = &[
        (1, &[(Y, 0, 0, 0, 1), (Y, 1, 63, 0, 1), (Y, 0, 0, 1, 0), (Y, 1, 63, 1, 0)]),
        (1, &[(Y, 0, 0, 0, 2), (Y, 0, 0, 2, 1), (Y, 0, 0, 1, 0)]),
        (1, &[(Y, 0, 0, 0, 0), (Y, 6, 63, 0, 0), (Y, 1, 5, 0, 0)]),
        // a band sent again at full precision, which libjpeg-turbo accepts
        (1, &[(Y, 0, 0, 0, 0), (Y, 0, 0, 0, 0)]),
        (3, &[(YCC, 0, 0, 0, 1), (&[3], 1, 63, 0, 0), (YCC, 0, 0, 1, 0), (Y, 1, 63, 0, 0)])
    ];
    #[rustfmt::skip]
    let illegal: &[(&str, u8, &[Scan])] = &[
        ("Ss after Se", 1, &[(Y, 0, 0, 0, 0), (Y, 5, 3, 0, 0)]),
        ("interleaved AC scan", 3, &[(YCC, 0, 0, 0, 0), (YCC, 1, 63, 0, 0)]),
        ("Al not Ah - 1", 1, &[(Y, 0, 0, 0, 2), (Y, 0, 0, 2, 0)]),
        ("AC before DC", 1, &[(Y, 1, 63, 0, 0), (Y, 0, 0, 0, 0)]),
        ("AC before DC, component 2", 3, &[(Y, 0, 0, 0, 0), (&[2], 1, 63, 0, 0)]),
        ("refined before coded", 1, &[(Y, 0, 0, 1, 0)]),
        ("refined twice", 1, &[(Y, 0, 0, 0, 1), (Y, 0, 0, 1, 0), (Y, 0, 0, 1, 0)]),
        ("bit skipped", 1, &[(Y, 0, 0, 0, 2), (Y, 0, 0, 1, 0)]),
        ("band restarted", 1, &[(Y, 0, 0, 0, 0), (Y, 1, 63, 0, 1), (Y, 1, 9, 0, 0)])
    ];
    let decode = |data: &[u8], strict: bool| {
        let options = DecoderOptions::default().set_strict_mode(strict);
        JpegDecoder::new_with_options(ZCursor::new(data), options).decode()
    };
    let mut failures = vec![];
    for (i, &(components, scans)) in legal.iter().enumerate() {
        if let Err(e) = decode(&progression(components, scans), true) {
            failures.push(format!("legal progression {i}: strict: {e:?}"));
        }
    }
    for &(case, components, scans) in illegal {
        let data = progression(components, scans);
        if let Err(e) = decode(&data, false) {
            failures.push(format!("{case}: lenient: {e:?}"));
        }
        match decode(&data, true) {
            Err(DecodeErrors::SosError(_)) => {}
            Err(e) => failures.push(format!("{case}: strict: {e:?}")),
            Ok(_) => failures.push(format!("{case}: strict: accepted"))
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

#[test]
fn test_panic_on_slice() {
    const JPEG_DATA: [u8; 1394] = [
        255, 216, 255, 224, 0, 16, 74, 70, 73, 70, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 255, 219, 0, 67, 0, 3,
        2, 2, 3, 2, 2, 3, 3, 3, 3, 4, 3, 3, 4, 5, 8, 5, 5, 4, 4, 5, 10, 7, 7, 6, 8, 12, 10, 12, 12, 11,
        10, 11, 11, 13, 14, 18, 16, 13, 14, 17, 14, 11, 11, 16, 22, 16, 17, 19, 20, 21, 21, 21, 12, 15,
        23, 24, 22, 20, 24, 18, 20, 21, 20, 255, 219, 0, 67, 1, 3, 4, 4, 5, 4, 5, 9, 5, 5, 9, 19, 13,
        11, 13, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
        20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
        20, 20, 20, 20, 255, 194, 0, 17, 8, 0, 100, 0, 100, 3, 1, 18, 0, 2, 17, 1, 3, 33, 1, 255, 196,
        0, 25, 0, 1, 0, 3, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 4, 255, 196, 0, 40,
        16, 0, 1, 2, 4, 1, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 6, 23, 85, 164, 210, 4, 7, 21, 24,
        25, 86, 99, 102, 162, 163, 165, 211, 225, 227, 255, 196, 0, 26, 1, 1, 1, 0, 3, 1, 1, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 7, 5, 8, 9, 6, 4, 255, 196, 0, 43, 17, 0, 1, 0, 6, 6, 11, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 2, 5, 22, 83, 162, 209, 1, 20, 100, 161, 210, 226, 3, 4, 19, 21, 24, 81,
        82, 97, 101, 163, 227, 255, 218, 0, 12, 3, 1, 0, 2, 17, 3, 0, 0, 0, 0, 83, 2, 0, 100, 0, 40, 0,
        48, 0, 68, 83, 8, 1, 1, 0, 3, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 5, 8, 9, 6, 4, 255,
        196, 46, 55, 0, 8, 0, 24, 0, 85, 11, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 5, 22, 83, 162, 209,
        1, 20, 100, 161, 210, 226, 3, 4, 19, 21, 24, 81, 82, 97, 101, 163, 227, 255, 218, 0, 12, 3, 1,
        0, 2, 17, 3, 0, 0, 0, 0, 83, 2, 0, 100, 0, 40, 0, 48, 0, 68, 83, 8, 0, 49, 46, 48, 92, 49, 46,
        48, 32, 40, 0, 0, 1, 85, 83, 253, 49, 52, 53, 51, 53, 57, 54, 55, 64, 74, 212, 120, 47, 92,
        123, 191, 57, 191, 109, 82, 132, 59, 170, 172, 253, 255, 255, 0, 0, 255, 251, 255, 188, 172,
        247, 255, 166, 189, 173, 160, 185, 170, 179, 179, 215, 255, 249, 255, 170, 172, 253, 255, 255,
        255, 215, 255, 239, 255, 170, 172, 253, 255, 155, 0, 40, 0, 17, 63, 0, 206, 128, 134, 29, 83,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 53, 164, 12, 100, 73, 42, 215, 188, 64, 198, 68, 146, 173, 123, 207,
        89, 81, 213, 250, 1, 1, 85, 83, 2, 0, 8, 82, 184, 125, 10, 56, 68, 12, 100, 73, 42, 215, 188,
        64, 199, 68, 146, 173, 123, 197, 71, 87, 233, 190, 153, 134, 165, 112, 250, 20, 112, 136, 24,
        200, 146, 85, 175, 120, 21, 25, 95, 166, 250, 102, 26, 149, 195, 232, 81, 194, 73, 243, 238,
        227, 159, 208, 207, 187, 142, 127, 68, 233, 185, 179, 71, 148, 231, 143, 19, 94, 31, 223, 241,
        25, 247, 113, 207, 232, 103, 221, 199, 63, 160, 220, 217, 163, 202, 56, 154, 240, 254, 255, 0,
        136, 207, 187, 142, 127, 67, 62, 238, 57, 253, 6, 230, 205, 30, 81, 196, 215, 135, 247, 252,
        70, 125, 220, 115, 250, 25, 247, 113, 207, 232, 55, 54, 104, 242, 142, 38, 188, 63, 191, 226,
        51, 238, 227, 159, 208, 207, 187, 142, 127, 65, 185, 179, 71, 148, 113, 53, 225, 253, 255, 255,
        255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
        255, 255, 255, 255, 255, 255, 255, 255, 0, 16, 255, 255, 255, 255, 255, 255, 255, 255, 255,
        255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
        255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 95, 214, 78, 225, 14, 220, 50, 254, 178, 119,
        13, 200, 176, 119, 122, 51, 12, 226, 209, 212, 72, 204, 67, 183, 12, 191, 172, 157, 194, 29,
        184, 101, 253, 100, 238, 27, 145, 96, 238, 244, 102, 25, 197, 163, 168, 145, 152, 135, 110, 25,
        127, 89, 59, 132, 59, 112, 203, 250, 201, 220, 55, 34, 193, 221, 232, 204, 51, 139, 71, 81, 35,
        49, 14, 220, 50, 254, 178, 119, 8, 118, 225, 151, 245, 147, 184, 110, 69, 131, 187, 209, 152,
        103, 22, 142, 162, 70, 98, 29, 184, 101, 253, 100, 238, 16, 237, 195, 47, 235, 39, 112, 220,
        139, 7, 119, 163, 48, 206, 45, 29, 68, 140, 196, 59, 112, 203, 250, 201, 220, 6, 228, 88, 59,
        189, 25, 134, 113, 104, 234, 36, 102, 93, 64, 170, 22, 192, 0, 0, 0, 0, 0, 0, 0, 0, 3, 133,
        224, 238, 25, 85, 0, 0, 0, 0, 0, 0, 0, 0, 0, 55, 22, 141, 217, 57, 217, 218, 236, 79, 144, 104,
        221, 147, 157, 157, 174, 196, 249, 13, 127, 106, 87, 15, 161, 71, 9, 150, 216, 104, 249, 13,
        27, 178, 115, 179, 181, 216, 159, 32, 209, 187, 39, 59, 59, 93, 137, 242, 6, 165, 112, 250, 20,
        112, 141, 134, 143, 144, 209, 187, 39, 43, 59, 93, 137, 242, 13, 27, 178, 115, 179, 181, 216,
        159, 32, 106, 87, 15, 161, 71, 8, 216, 72, 250, 149, 236, 103, 31, 140, 238, 196, 0, 1, 0, 110,
        120, 88, 15, 1, 247, 143, 129, 0, 110, 108, 209, 229, 50, 181, 110, 227, 88, 15, 1, 247, 143,
        128, 214, 3, 192, 125, 227, 224, 27, 155, 52, 121, 69, 91, 184, 214, 3, 192, 125, 227, 224, 53,
        128, 240, 31, 120, 248, 6, 230, 205, 30, 81, 86, 238, 53, 128, 240, 31, 120, 248, 13, 96, 60,
        7, 222, 62, 1, 185, 179, 71, 148, 85, 187, 141, 96, 60, 7, 222, 62, 3, 88, 15, 1, 247, 143,
        128, 110, 108, 209, 229, 21, 110, 227, 88, 15, 1, 247, 143, 128, 214, 3, 192, 125, 227, 224,
        27, 155, 52, 121, 69, 91, 184, 214, 3, 192, 125, 227, 224, 3, 115, 102, 143, 40, 171, 119, 49,
        100, 45, 148, 203, 42, 18, 184, 66, 215, 60, 178, 161, 43, 137, 89, 246, 136, 90, 231, 150, 84,
        37, 112, 133, 174, 121, 101, 66, 87, 0, 33, 107, 158, 89, 80, 149, 194, 22, 185, 229, 149, 9,
        92, 0, 133, 174, 121, 101, 66, 87, 8, 90, 231, 150, 84, 37, 112, 2, 22, 185, 229, 149, 9, 92,
        33, 107, 158, 89, 80, 149, 192, 8, 90, 231, 150, 84, 37, 112, 133, 174, 121, 101, 66, 87, 0,
        33, 107, 158, 89, 80, 149, 192, 3, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 14, 171, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 11, 250, 23, 54, 37, 149, 10, 220, 33, 115, 98, 89, 80, 173, 192, 8, 92, 216, 150,
        84, 43, 112, 133, 205, 137, 101, 66, 183, 0, 33, 115, 98, 89, 80, 173, 194, 23, 54, 37, 149,
        10, 220, 0, 133, 205, 137, 101, 66, 183, 8, 92, 216, 150, 84, 43, 112, 2, 23, 54, 37, 149, 10,
        240, 33, 115, 98, 89, 80, 173, 192, 8, 92, 216, 150, 84, 43, 112, 133, 205, 137, 101, 66, 183,
        0, 33, 115, 98, 89, 80, 173, 192, 2, 84, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 63, 255, 217, 0,
    ];
    let  _ = JpegDecoder::new(ZCursor::new(JPEG_DATA)).decode();
}


#[test]
fn progressive_eob_run_ends_at_scan_and_restart_boundaries() {
    let check = |data: &[u8], valid| {
        assert_strict_completion(data, valid);
        let options = DecoderOptions::default().set_strict_mode(true);
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
        let mut rows = decoder.scanline_output_complete();
        rows.start().unwrap();
        assert_eq!(rows.finish().is_ok(), valid);
    };
    let source = include_bytes!("images/progressive-ac-control.jpg");
    for restart in [true, false] {
        let mut valid = source.to_vec();
        if !restart {
            // Keep the first two blocks of each scan and disable restarts.
            for range in scan_data(&valid).into_iter().rev() {
                valid.drain(range.start + 1..range.end);
            }
            let sof = valid.windows(2).position(|m| m == [0xff, 0xc2]).unwrap();
            valid[sof + 8] = 16;
            let dri = valid.windows(2).position(|m| m == [0xff, 0xdd]).unwrap();
            valid[dri + 5] = 0;
        }
        check(&valid, true);
        for ac_scan in &scan_data(&valid)[1..] {
            let mut overrun = valid.clone();
            // The AC code 0 followed by one extra bit gives a run of two or three blocks.
            overrun[ac_scan.start] |= 0x40;
            check(&overrun, false);
        }
    }
}

#[test]
fn strict_progressive_restart_before_remaining_mcus() {
    // Constant grayscale controls encoded with cjpeg. The AC scans have four
    // MCUs, restarting every two. The DC scans have five, restarting every four.
    let ac = include_bytes!("images/progressive-ac-control.jpg").as_slice();
    let dc = include_bytes!("images/progressive-dc-control.jpg").as_slice();
    for (data, scan) in [(ac, 1), (ac, 2), (dc, 1)] {
        let range = &scan_data(data)[scan];
        let rst = data[range.clone()].windows(2).position(|m| m == [0xff, 0xd0]).unwrap();
        let mut short = data[..range.start + rst].to_vec();
        short.extend([0xff, 0xd9]);
        for (input, complete) in [(data, true), (&short[..], false)] {
            assert_strict_completion(input, complete);
            let options = DecoderOptions::default().set_strict_mode(true);
            let mut decoder = JpegDecoder::new_with_options(ZCursor::new(input), options);
            let mut session = decoder.scanline_output();
            session.start().unwrap();
            if complete {
                assert_eq!(session.finish().unwrap(), zune_jpeg::ScanlineStatus::Complete);
            } else {
                assert!(matches!(session.finish(), Err(DecodeErrors::FormatStatic(_))));
            }
        }
    }
}

#[cfg(feature = "arith")]
#[test]
fn strict_arithmetic_ac_band_must_include_the_coded_coefficient() {
    // cjpeg encoded an 8x8 vertical grayscale ramp. AC coefficient 1 is
    // zero and coefficient 2 is nonzero in its second scan.
    let valid = include_bytes!("images/progressive-arith-control.jpg");
    assert_strict_completion(valid, true);
    let mut narrow = valid.to_vec();
    let entropy_start = scan_data(valid)[1].start;
    narrow[entropy_start - 2] = 1; // Se
    assert_strict_completion(&narrow, false);
    assert_eq!(decode_luma(&narrow, false).unwrap().len(), 64);
}

#[cfg(feature = "arith")]
#[test]
fn strict_arithmetic_ac_overrun_at_eof() {
    let valid = include_bytes!("images/progressive-arith-control.jpg");
    let entropy = scan_data(valid)[1].clone();
    let mut input = valid[..entropy.end].to_vec();
    input[entropy.start - 2] = 1; // Se
    input.extend([0x01, 0xff, 0xd9]);

    for cutoff in [entropy.end, entropy.end + 1, input.len()] {
        let data = &input[..cutoff];
        for incremental in [false, true] {
            let options = DecoderOptions::default().set_strict_mode(true);
            let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
            decoder.set_incremental_mode(incremental);
            let err = decoder.decode().unwrap_err();
            if cutoff == entropy.end {
                assert!(err.is_recoverable_eof(), "incremental={incremental}: {err:?}");
            } else {
                assert!(
                    matches!(err, DecodeErrors::FormatStatic("Invalid progressive AC code")),
                    "incremental={incremental}, cutoff={cutoff}: {err:?}"
                );
            }
        }
        let raw = strict_raw_rows(data);
        if cutoff == entropy.end {
            assert_eq!(raw.unwrap(), RawImcuRowStatus::NeedMoreInput);
        } else {
            assert!(matches!(raw, Err(DecodeErrors::FormatStatic("Invalid progressive AC code"))), "{raw:?}");
        }
    }
}

#[test]
fn strict_progressive_dnl_only_after_first_scan() {
    let source = progression(1, &[(&[1], 0, 0, 0, 0), (&[1], 1, 63, 0, 0)]);
    for (index, scan) in scan_data(&source).into_iter().enumerate() {
        for metadata in [&[][..], &[0xff, 0xfe, 0, 2]] {
            let mut image = source.clone();
            image.splice(
                scan.end..scan.end,
                metadata.iter().copied().chain([0xff, 0xdc, 0, 4, 0, 8]),
            );
            let valid = index == 0;
            let expected_offset = valid.then_some(image.len());
            let mut packed = strict_decoder(&image);
            assert_eq!(packed.decode().is_ok(), valid);
            assert_eq!(packed.eoi_offset(), expected_offset);
            let mut raw = strict_decoder(&image);
            let result = raw_rows(&mut raw);
            if valid {
                assert_eq!(result.unwrap(), RawImcuRowStatus::Complete);
            } else {
                assert!(result.is_err());
            }
            assert_eq!(raw.eoi_offset(), expected_offset);
            let mut lines = strict_decoder(&image);
            assert_eq!(complete_scanlines(&mut lines).is_ok(), valid);
            assert_eq!(lines.eoi_offset(), expected_offset);
        }
    }
}

#[test]
fn first_progressive_scan_must_end_at_its_marker() {
    let source = progression(1, &[(&[1], 0, 0, 0, 0), (&[1], 1, 63, 0, 0)]);
    let at = scan_data(&source)[0].end;
    let mut extra = source.clone();
    extra.insert(at, 0x71);
    for (bytes, valid) in [(&source, true), (&extra, false)] {
        let options = DecoderOptions::default().set_strict_mode(true);
        let mut frame = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
        assert_eq!(frame.decode().is_ok(), valid);
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
        let mut rows = decoder.scanline_output_complete();
        rows.start().unwrap();
        assert_eq!(rows.finish().is_ok(), valid);
    }
}

#[test]
fn eoi_offset_waits_for_the_last_valid_stripe() {
    let mut image = four_mcus(
        progression(3, &[(&[1, 2, 3], 0, 0, 0, 0), (&[1], 1, 63, 0, 0)]),
        &[3, 1],
        0,
    );
    let mut decoder = strict_decoder(&image);
    decoder.scanline_output_complete().start().unwrap();
    assert_eq!(decoder.eoi_offset(), None);
    decoder
        .scanline_output_complete()
        .skip_scanlines(8)
        .unwrap();
    assert_eq!(decoder.eoi_offset(), None);
    decoder.scanline_output_complete().finish().unwrap();
    assert_eq!(decoder.eoi_offset(), Some(image.len()));

    let first = scan_data(&image)[0].start;
    image[first] = 0x80; // The DC table has no code starting with 1.
    let mut decoder = strict_decoder(&image);
    let mut lines = decoder.scanline_output_complete();
    lines.start().unwrap();
    let stride = lines.output_row_bytes().unwrap();
    assert!(lines.read_scanlines(&mut vec![0; stride], stride).is_err());
    drop(lines);
    assert_eq!(decoder.eoi_offset(), None);
}

#[test]
fn eoi_offset_is_scoped_to_the_current_decode() {
    let image = one_mcu(&[(1, 1); 3], &[&[1, 2, 3]]);
    let mut decoder = strict_decoder(&image);
    decoder.decode().unwrap();
    assert_eq!(decoder.eoi_offset(), Some(image.len()));
    decoder.set_cancel(|| true);
    assert!(matches!(decoder.decode(), Err(DecodeErrors::Cancelled)));
    assert_eq!(decoder.eoi_offset(), None);
    decoder.set_cancel(zune_jpeg::NeverCancel);
    decoder.decode().unwrap();
    assert_eq!(decoder.eoi_offset(), Some(image.len()));
    decoder.set_options(DecoderOptions::default());
    assert_eq!(decoder.eoi_offset(), None);
    for scale in [JpegScale::Full, JpegScale::Half] {
        let mut pixels = vec![0; decoder.scaled_output_buffer_size(scale).unwrap()];
        decoder.decode_scaled_into(scale, &mut pixels).unwrap();
        assert_eq!(decoder.eoi_offset(), Some(image.len()));
        let short = decoder.decode_scaled_into(scale, &mut []);
        assert!(matches!(short, Err(DecodeErrors::TooSmallOutput(..))));
        assert_eq!(decoder.eoi_offset(), None);
        decoder.decode_scaled_into(scale, &mut pixels).unwrap();
        assert_eq!(decoder.eoi_offset(), Some(image.len()));
    }
}

#[test]
fn eoi_offset_cleared_on_short_raw_replay() {
    let image = one_mcu(&[(1, 1)], &[&[1]]);
    for strided in [false, true] {
        let mut decoder = strict_decoder(&image);
        decoder.decode_headers().unwrap();
        let mut plane = [0; 64];
        {
            let mut raw = decoder.raw_output();
            raw.decode_into_planes(&mut [&mut plane]).unwrap();
            let short = if strided {
                raw.decode_into_planes_strided(&mut [&mut plane[..63]], &[8])
            } else {
                raw.decode_into_planes(&mut [&mut plane[..63]])
            };
            assert!(matches!(short, Err(DecodeErrors::TooSmallOutput(64, 63))));
        }
        assert_eq!(decoder.eoi_offset(), None);
        decoder.raw_output().decode_into_planes(&mut [&mut plane]).unwrap();
        assert_eq!(decoder.eoi_offset(), Some(image.len()));
    }
}

#[test]
fn eoi_offset_survives_short_scaled_output_during_scanlines() {
    let image = progression(1, &[(&[1], 0, 0, 0, 0), (&[1], 1, 63, 0, 0)]);
    let mut decoder = strict_decoder(&image);
    {
        let mut lines = decoder.scanline_output_complete();
        lines.start().unwrap();
        let stride = lines.output_row_bytes().unwrap();
        assert_eq!(
            lines.read_scanlines(&mut vec![0; stride], stride).unwrap(),
            ScanlineReadStatus::RowsProcessed { rows: 1 }
        );
    }
    assert!(matches!(
        decoder.decode_scaled_into(JpegScale::Half, &mut []),
        Err(DecodeErrors::TooSmallOutput(..))
    ));
    assert_eq!(
        decoder.scanline_output_complete().finish().unwrap(),
        zune_jpeg::ScanlineStatus::Complete
    );
    assert_eq!(decoder.eoi_offset(), Some(image.len()));
}

#[test]
fn eoi_offset_survives_short_scaled_output_during_raw_rows() {
    let image = one_mcu(&[(1, 1)], &[&[1]]);
    let mut decoder = strict_decoder(&image);
    decoder.decode_headers().unwrap();
    let mut plane = [0; 64];
    assert!(matches!(
        decoder.raw_output().decode_next_imcu_row(&mut [&mut plane], &[8]).unwrap(),
        RawImcuRowStatus::RowReady { .. }
    ));
    assert!(matches!(
        decoder.decode_scaled_into(JpegScale::Half, &mut []),
        Err(DecodeErrors::TooSmallOutput(..))
    ));
    assert_eq!(
        decoder.raw_output().decode_next_imcu_row(&mut [&mut plane], &[8]).unwrap(),
        RawImcuRowStatus::Complete
    );
    assert_eq!(decoder.eoi_offset(), Some(image.len()));
}

#[test]
fn eoi_offset_of_first_image() {
    for frame in [
        one_mcu(&[(1, 1)], &[&[1]]),
        progression(1, &[(&[1], 0, 0, 0, 0), (&[1], 1, 63, 0, 0)]),
    ] {
        let bytes = frame.repeat(2);
        let options = DecoderOptions::default().set_strict_mode(true);
        for scanlines in [false, true] {
            let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&bytes), options);
            if scanlines {
                let mut rows = decoder.scanline_output_complete();
                rows.start().unwrap();
                assert_eq!(rows.finish().unwrap(), zune_jpeg::ScanlineStatus::Complete);
            } else {
                decoder.decode().unwrap();
            }
            assert_eq!(decoder.eoi_offset(), Some(frame.len()));
        }
    }
}

fn indexed_overview(data: &[u8], scale: JpegScale) -> Result<(), DecodeErrors> {
    let mut decoder = JpegDecoder::new(ZCursor::new(data));
    decoder.decode_headers()?;
    let mut pixels = vec![0; decoder.scaled_output_buffer_size(scale).unwrap()];
    decoder
        .into_indexed_with_scaled_output(scale, &mut pixels)?
        .unwrap();
    Ok(())
}

fn check_overview_error(data: &[u8], case: &str) {
    let full = indexed_overview(data, JpegScale::Full).expect_err(case);
    let dc = indexed_overview(data, JpegScale::Eighth).expect_err(case);
    assert_eq!(
        core::mem::discriminant(&dc),
        core::mem::discriminant(&full),
        "{case}"
    );
    assert_eq!(dc.to_string(), full.to_string(), "{case}");
}

#[test]
fn strict_sequential_symbols_match_with_and_without_coefficients() {
    // All AC codes have length two: 00 = EOB, 01 = ZRL, 10 = the case symbol.
    // Two ZRLs and a run of 14 with +1 leave exactly 16 slots for the last ZRL.
    for (name, dc, symbol, ac, len, valid) in [
        ("ZRL through 63", 0, 0xe1, 0b1011_0101, 9, true),
        ("ZRL through 64", 0, 0xe1, 0b01_01_01_01, 8, false),
        ("reserved EOB", 0, 0x10, 0b10, 2, false),
        ("DC category 11", 11, 0xe1, 0b00, 2, true),
        ("DC category 12", 12, 0xe1, 0b00, 2, false),
        ("AC category 10", 0, 0x0a, 0b101 << 11, 14, true),
        ("AC category 11", 0, 0x0b, 0b101 << 12, 15, false)
    ] {
        let mut data = one_mcu(&[(1, 1)], &[&[1]]);
        let dht = data.windows(2).position(|p| p == [255, 196]).unwrap();
        data[dht + 21] = dc;
        let ac_dht = dht + 22;
        data[ac_dht + 3] += 2;
        data[ac_dht + 5..ac_dht + 7].copy_from_slice(&[0, 3]);
        data.splice(ac_dht + 22..ac_dht + 22, [0xf0, symbol]);
        let mut bits = Bits::new();
        bits.put(0, 1);
        bits.put(0, dc);
        bits.put(ac, len);
        let last = data.len() - 3;
        data.splice(last..last + 1, bits.finish());
        assert!(decode_luma(&data, false).is_ok(), "{name} lenient");
        assert_eq!(decode_luma(&data, true).is_ok(), valid, "{name} strict");
        let decoder = || JpegDecoder::new(ZCursor::new(&data));
        assert_eq!(decoder().into_indexed().is_ok(), valid, "{name} validation");
        if valid {
            indexed_overview(&data, JpegScale::Eighth).unwrap();
            indexed_overview(&data, JpegScale::Full).unwrap();
        } else {
            check_overview_error(&data, name);
        }
    }
}

#[test]
fn dc_only_overview_preserves_entropy_and_marker_errors() {
    for length in [3, 12] {
        check_overview_error(&ac_run_past_end(Layout::Baseline, length, 0x91), "AC run");
    }

    // The marker is read ahead during the first EOB. That code consumes the
    // last 16 buffered bits, so the second component starts at the marker.
    let mut data = one_mcu(&[(1, 1); 3], &[&[1, 2, 3]]);
    let dht = data.windows(2).position(|p| p == [255, 196]).unwrap();
    data[dht + 5] = 0;
    data[dht + 9] = 1; // five-bit DC code and eleven magnitude bits
    data[dht + 21] = 11;
    let ac = dht + 22;
    data[ac + 5] = 0;
    data[ac + 20] = 1; // sixteen-bit EOB
    let entropy = scan_data(&data)[0].clone();
    data.splice(entropy, [0, 0, 0, 0, 255, 254, 0, 2]);
    let error = indexed_overview(&data, JpegScale::Full).unwrap_err();
    assert!(
        matches!(&error, DecodeErrors::Format(message) if message == "No more bytes left in stream before marker"),
        "{error:?}"
    );
    check_overview_error(&data, "marker at block start");

    let source = include_bytes!("images/region-gray-dri7.jpg");
    let entropy = scan_data(source)[0].clone();
    let marker = |code| {
        entropy.start
            + source[entropy.clone()]
                .windows(2)
                .position(|p| p == [255, code])
                .unwrap()
    };
    let mut data = source.to_vec();
    data[marker(0xd0) + 1] = 0xd1;
    check_overview_error(&data, "wrong restart");
    let mut data = source.to_vec();
    data.insert(marker(0), 255);
    check_overview_error(&data, "fill before stuffed byte");

    let data = ac_run_past_end(Layout::Baseline, 12, 0x21);
    let cut = scan_data(&data)[0].start + 2;
    check_overview_error(&data[..cut], "truncated AC");
    let mut premature_marker = data[..cut].to_vec();
    premature_marker.extend([255, 217]);
    check_overview_error(&premature_marker, "EOI during AC");
    let mut data = source.to_vec();
    data.splice(entropy.end..entropy.end, [255, 220, 0, 4, 0, 1]);
    check_overview_error(&data, "inconsistent DNL");
}

#[test]
fn eighth_scale_keeps_ac_in_each_component_with_a_larger_transform() {
    for sampling in [&[(2, 2), (1, 1), (1, 1)], &[(1, 1), (2, 2), (1, 1)]] {
        let mut data = one_mcu(sampling, &[&[1, 2, 3]]);
        let dht = data.windows(2).rposition(|p| p == [255, 196]).unwrap();
        // AC codes 00 = EOB and 01 = a size-one coefficient at zig-zag 1.
        data[dht + 3] += 1;
        data[dht + 5..dht + 7].copy_from_slice(&[0, 2]);
        data.insert(dht + 22, 1);
        let mut bits = Bits::new();
        for &(h, v) in sampling {
            for _ in 0..h * v {
                bits.put(0b001100, 6);
            }
        }
        let entropy = scan_data(&data)[0].clone();
        data.splice(entropy, bits.finish());

        let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::YCbCr);
        let make = || JpegDecoder::new_with_options(ZCursor::new(&data), options);
        let mut reference = [0; 12];
        make()
            .decode_scaled_into(JpegScale::Eighth, &mut reference)
            .unwrap();
        let mut packed = [0; 12];
        make()
            .into_indexed_with_scaled_output(JpegScale::Eighth, &mut packed)
            .unwrap()
            .unwrap();
        assert_eq!(packed, reference);
        for (c, factors) in sampling.iter().enumerate() {
            assert_eq!(
                packed[c] == packed[c + 3],
                *factors == (2, 2),
                "{sampling:?}, {c}"
            );
        }
    }
}

#[test]
fn indexed_headers_reject_skipped_bytes_but_allow_marker_fill() {
    for (gap, valid) in [([0xde, 0xad, 0xbe, 0xef], false), ([0xff; 4], true)] {
        let mut image = one_mcu(&[(1, 1)], &[&[1]]);
        let sof = image.windows(2).position(|m| m == [0xff, 0xc0]).unwrap();
        image.splice(sof..sof, gap);
        for cached in [false, true] {
            let make = || {
                let mut decoder = JpegDecoder::new(ZCursor::new(&image));
                if cached {
                    decoder.decode_headers().unwrap();
                }
                decoder
            };
            let check = |result: Result<bool, DecodeErrors>| {
                if valid {
                    assert!(result.unwrap());
                } else {
                    assert!(matches!(result, Err(DecodeErrors::FormatStatic(_))), "cached={cached}");
                }
            };
            check(make().can_index());
            check(make().into_indexed().map(|index| index.is_some()));
            check(make().into_lazy_indexed().map(|index| index.is_some()));
        }
    }
}

#[test]
fn can_index_revalidates_lenient_input_colorspace() {
    let image = one_mcu(&[(1, 1); 2], &[&[1, 2]]);
    let make = || JpegDecoder::new(ZCursor::new(&image));
    let direct = make().can_index().unwrap_err();
    assert!(matches!(direct, DecodeErrors::Format(_)));

    let mut cached = make();
    cached.decode_headers().unwrap();
    let colorspace = cached.input_colorspace();
    assert!(matches!(colorspace, Some(ColorSpace::MultiBand(_))));
    let error = cached.can_index().unwrap_err();
    assert!(matches!(error, DecodeErrors::Format(_)));
    assert_eq!(error.to_string(), direct.to_string());
    assert_eq!(cached.input_colorspace(), colorspace);
}

#[test]
fn indexed_builders_require_strict_baseline_sos_with_cached_headers() {
    let ycc = &[(1, 1); 3];
    let mut cases = vec![
        one_mcu(ycc, &[&[2, 1, 3]]),
        one_mcu(&[(2, 2); 3], &[&[1, 2, 3]]),
    ];
    for params in [[1, 63, 0], [0, 62, 0], [0, 63, 0x10], [0, 63, 1]] {
        let mut data = one_mcu(ycc, &[&[1, 2, 3]]);
        let sos = data.windows(2).position(|p| p == [255, 218]).unwrap();
        data[sos + 11..sos + 14].copy_from_slice(&params);
        cases.push(data);
    }
    for data in cases {
        let make = || JpegDecoder::new(ZCursor::new(&data));
        make().decode().unwrap();
        for cached in [false, true] {
            for overview in [false, true] {
                let mut decoder = make();
                if cached {
                    decoder.decode_headers().unwrap();
                }
                let result = if overview {
                    decoder
                        .into_indexed_with_scaled_output(zune_jpeg::JpegScale::Eighth, &mut [0; 12])
                } else {
                    decoder.into_indexed()
                };
                assert!(
                    matches!(result, Err(DecodeErrors::SosError(_))),
                    "cached={cached} overview={overview}"
                );
            }
        }
    }
}

#[test]
fn subsampled_first_component_uses_sequential_luma_output() {
    use zune_jpeg::JpegScale;
    for sampling in [&[(1, 1), (2, 1), (1, 1)], &[(1, 1), (1, 2), (1, 1)]] {
        let mut data = one_mcu(sampling, &[&[1, 2, 3]]);
        let sof = data.windows(2).position(|p| p == [255, 192]).unwrap();
        data[sof + 5..sof + 9].copy_from_slice(&[0, 4, 0, 7]);
        let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::Luma);
        let make = || JpegDecoder::new_with_options(ZCursor::new(&data), options);
        let mut decoder = make();
        decoder.decode_headers().unwrap();
        let size = decoder.scaled_output_buffer_size(JpegScale::Full).unwrap();
        let mut frame = vec![0; size];
        decoder
            .decode_scaled_into(JpegScale::Full, &mut frame)
            .unwrap();
        assert!(decoder.into_indexed().unwrap().is_none());
        let mut out = vec![91; size];
        assert!(make()
            .into_indexed_with_scaled_output(JpegScale::Full, &mut out)
            .unwrap()
            .is_none());
        assert_eq!(out, vec![91; size]);
        assert!(JpegDecoder::new(ZCursor::new(&data))
            .into_indexed()
            .unwrap()
            .is_some());
    }
}
