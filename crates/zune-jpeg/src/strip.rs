//! Scan-local entropy cursors for stable converted output from seekable input.
use crate::{
    bitstream::{BitStream, BitStreamHuffman, BitstreamStateSnapshot},
    decoder::{EntropyTables, McuDecodeOutput, SosParamsSnapshot, MAX_COMPONENTS},
    errors::DecodeErrors,
    headers::parse_sos,
    marker::Marker,
    mcu_prog::ScanRows,
    misc::setup_component_params,
    JpegDecoder,
};
use alloc::{boxed::Box, vec::Vec};
use zune_core::{bytestream::ZByteReaderTrait, colorspace::ColorSpace};

// Bulk reads avoid seeking to check EOF on every entropy byte in file readers.
pub(crate) fn next_marker<T: ZByteReaderTrait>(
    decoder: &mut JpegDecoder<T>, resume: &mut usize, strict_stuffing: bool,
    mut restart: impl FnMut(u8, usize) -> Result<(), DecodeErrors>,
) -> Result<Marker, DecodeErrors> {
    const BLOCK: usize = 4096;
    let mut scratch = [0; BLOCK];
    let mut prefix = 0;
    let mut start = *resume;
    loop {
        decoder.check_cancelled()?;
        let mut marker = Ok(None);
        let mut scan = |buf: &[u8]| {
            let buf = &buf[..buf.len().min(BLOCK)];
            let mut i = 0;
            while i < buf.len() {
                if prefix == 0 {
                    let Some(offset) = memchr::memchr(0xff, &buf[i..]) else {
                        break;
                    };
                    i += offset + 1;
                    prefix = 1;
                    continue;
                }
                let code = buf[i];
                i += 1;
                match code {
                    0xff => {
                        prefix = 2;
                        continue;
                    }
                    0 if strict_stuffing && prefix == 2 => {
                        marker = Err(DecodeErrors::FormatStatic(
                            "Marker fill before stuffed entropy byte",
                        ));
                        return i;
                    }
                    0 => {}
                    0xd0..=0xd7 => {
                        let after = start
                            .checked_add(i)
                            .ok_or(DecodeErrors::FormatStatic("Scan offset exceeds usize"));
                        if let Err(e) = after.and_then(|pos| restart(code - 0xd0, pos)) {
                            marker = Err(e);
                            return i;
                        }
                    }
                    _ => {
                        marker = Ok(Some(code));
                        return i;
                    }
                }
                prefix = 0;
            }
            buf.len()
        };
        let count = if let Some(count) = decoder.stream.consume_buffered(&mut scan)? {
            count
        } else {
            let read = decoder.stream.read_bytes(&mut scratch)?;
            let used = scan(&scratch[..read]);
            if used < read {
                decoder.stream.rewind(read - used)?;
            }
            used
        };
        if count == 0 {
            return Err(DecodeErrors::ExhaustedData);
        }
        start = start
            .checked_add(count)
            .ok_or(DecodeErrors::FormatStatic("Scan offset exceeds usize"))?;
        if let Some(code) = marker? {
            *resume = start - 2;
            return Marker::from_u8(code)
                .ok_or(DecodeErrors::FormatStatic("Unknown inter-scan marker"));
        }
        *resume = start - usize::from(prefix != 0);
    }
}

#[cfg(feature = "arith")]
#[derive(Clone, Copy)]
struct ArithmeticContexts {
    dc: [crate::bitstream_arith::ArithDCTables; MAX_COMPONENTS],
    ac: [crate::bitstream_arith::ArithACTables; MAX_COMPONENTS],
}

#[derive(Clone, Copy)]
struct ScanCursor {
    stopped: bool,
    position: usize,
    todo: usize,
    predictions: [(i32, i32); MAX_COMPONENTS],
    entropy: BitstreamStateSnapshot,
}

impl ScanCursor {
    fn initial(position: usize, restart: usize) -> Self {
        Self {
            stopped: false,
            position,
            todo: if restart == 0 { usize::MAX } else { restart },
            predictions: [(0, 0); MAX_COMPONENTS],
            entropy: BitstreamStateSnapshot::None,
        }
    }
}

struct Scan {
    sos: SosParamsSnapshot,
    cursor: ScanCursor,
    marker_end: usize,
    table_bank: usize,
    restart: usize,
    #[cfg(feature = "arith")]
    arithmetic: Option<Box<[ArithmeticContexts; 2]>>,
    pending: Option<ScanCursor>,
}

pub(crate) struct StripDecoder {
    truncated: bool,
    terminated: bool,
    resume: usize,
    tables_changed: bool,
    inter_scan_markers: usize,
    seen: [bool; MAX_COMPONENTS],
    scans: Vec<Scan>,
    // Keep each expanded table bank in place as the scan index grows.
    #[allow(clippy::vec_box)]
    tables: Vec<Box<EntropyTables>>,
    end: usize,
    pub(crate) eoi_offset: Option<usize>,
    blocks: [Vec<i16>; MAX_COMPONENTS],
}

// One contiguous group per boundary. The implicit origin needs only SOS
// offsets. All table banks and scan parameters stay in the directory.
pub(crate) struct StripCheckpoints {
    starts: Box<[usize]>,
    cursors: Vec<ScanCursor>,
    spacing: usize,
    limit: usize,
}

impl StripCheckpoints {
    pub(crate) fn new(index: &StripDecoder, strips: usize, budget: usize) -> Self {
        const INITIAL_SPACING: usize = 8;
        let starts = index.scans.iter().map(|s| s.cursor.position).collect();
        let bytes = index.scans.len() * core::mem::size_of::<ScanCursor>();
        Self {
            starts,
            cursors: Vec::new(),
            spacing: INITIAL_SPACING,
            limit: (budget / bytes).min((strips - 1) / INITIAL_SPACING),
        }
    }

    pub(crate) fn bytes(&self) -> usize {
        self.cursors.capacity() * core::mem::size_of::<ScanCursor>()
    }

    pub(crate) fn directory_bytes(&self) -> usize {
        core::mem::size_of_val(&*self.starts)
    }

    pub(crate) fn max_bytes(&self) -> usize {
        self.limit * self.starts.len() * core::mem::size_of::<ScanCursor>()
    }

    pub(crate) fn record(&mut self, index: &StripDecoder, strip: usize) {
        let scans = self.starts.len();
        let count = self.cursors.len() / scans;
        if self.limit == 0 || strip != (count + 1) * self.spacing {
            return;
        }
        if count == self.limit {
            // Keep boundaries 2, 4, ... in place without a second allocation.
            for i in 0..count / 2 {
                let start = (2 * i + 1) * scans;
                self.cursors.copy_within(start..start + scans, i * scans);
            }
            self.cursors.truncate(count / 2 * scans);
            self.spacing *= 2;
            if strip % self.spacing != 0 {
                return;
            }
        } else if self.cursors.len() == self.cursors.capacity() {
            let capacity = (2 * count).max(1).min(self.limit);
            self.cursors.reserve_exact((capacity - count) * scans);
        }
        self.cursors.extend(index.scans.iter().map(|s| s.cursor));
    }

    pub(crate) fn nearest(&self, strip: usize) -> usize {
        (strip / self.spacing).min(self.cursors.len() / self.starts.len()) * self.spacing
    }

    pub(crate) fn restore(&self, index: &mut StripDecoder, strip: usize) {
        for (i, scan) in index.scans.iter_mut().enumerate() {
            scan.pending = None;
            scan.cursor = if strip == 0 {
                ScanCursor::initial(self.starts[i], scan.restart)
            } else {
                self.cursors[(strip / self.spacing - 1) * self.starts.len() + i]
            };
        }
    }
}

impl StripDecoder {
    pub(crate) fn release_blocks(&mut self) {
        self.blocks = Default::default();
    }

    pub(crate) fn block_bytes(&self) -> usize {
        self.blocks.iter().map(Vec::capacity).sum::<usize>() * core::mem::size_of::<i16>()
    }

    pub(crate) fn index<T: ZByteReaderTrait>(
        decoder: &mut JpegDecoder<T>,
    ) -> Result<Self, DecodeErrors> {
        setup_component_params(decoder)?;
        if decoder.is_interleaved && decoder.input_colorspace == ColorSpace::Luma {
            decoder.reset_params();
            setup_component_params(decoder)?;
        }
        for component in &mut decoder.components {
            component.progressive_bits.fill(-1);
            component.progressive_dc_seen = false;
        }
        let mut index = Self {
            scans: Vec::new(),
            tables: Vec::new(),
            seen: [false; MAX_COMPONENTS],
            tables_changed: true,
            inter_scan_markers: 0,
            end: 0,
            eoi_offset: None,
            truncated: false,
            terminated: false,
            resume: decoder.stream_position()?,
            blocks: Default::default(),
        };
        index.add_scan(decoder)?;
        Ok(index)
    }

    fn add_scan<T: ZByteReaderTrait>(
        &mut self, decoder: &mut JpegDecoder<T>,
    ) -> Result<(), DecodeErrors> {
        if self.scans.len() >= decoder.options.jpeg_get_max_scans() {
            return Err(DecodeErrors::FormatStatic("Too many JPEG scans"));
        }
        let sos = decoder.capture_sos_params();
        for &k in &sos.z_order[..usize::from(sos.num_scans)] {
            if decoder.is_progressive && !decoder.is_arithmetic && decoder.options.strict_mode() {
                // DC refinement reads a raw bit. All other scans use one Huffman selector.
                let invalid = if sos.spec_start == 0 {
                    sos.succ_high == 0 && sos.dc_huff_tables[k] >= MAX_COMPONENTS
                } else {
                    sos.ac_huff_tables[k] >= MAX_COMPONENTS
                };
                if invalid {
                    return Err(DecodeErrors::SosError(
                        "Invalid progressive Huffman table selector".into(),
                    ));
                }
            }
            if !decoder.is_progressive && self.seen[k] {
                return Err(DecodeErrors::FormatStatic(
                    "Repeated sequential component scan",
                ));
            }
            self.seen[k] |= !decoder.is_progressive || (sos.spec_start == 0 && sos.succ_high == 0);
        }
        if self.tables_changed && !decoder.is_arithmetic {
            self.tables.push(Box::new(decoder.entropy_tables.clone()));
            self.tables_changed = false;
        }
        self.scans.push(Scan {
            sos,
            marker_end: 0,
            table_bank: self.tables.len().saturating_sub(1),
            restart: decoder.restart_interval,
            #[cfg(feature = "arith")]
            arithmetic: decoder.is_arithmetic.then(|| {
                crate::bitstream_arith::BitStreamArithmetic::reset_arith_tables(
                    &mut decoder.entropy_tables,
                );
                Box::new(
                    [ArithmeticContexts {
                        dc: decoder.entropy_tables.dc_arithmetic,
                        ac: decoder.entropy_tables.ac_arithmetic,
                    }; 2],
                )
            }),
            cursor: ScanCursor::initial(decoder.stream_position()?, decoder.restart_interval),
            pending: None,
        });
        if decoder.is_progressive {
            decoder.accept_progressive_precision();
        }
        Ok(())
    }

    pub(crate) fn index_remaining<T: ZByteReaderTrait>(
        &mut self, decoder: &mut JpegDecoder<T>, allow_truncated: bool, skip_trailer_metadata: bool,
    ) -> Result<(), DecodeErrors> {
        decoder.stream.set_position(self.resume)?;
        let mut deferred_metadata = None;
        let strict = decoder.options.strict_mode();
        loop {
            let pending_sequential = !decoder.is_progressive
                && self.seen[..decoder.components.len()].contains(&false);
            let marker = if self.inter_scan_markers == 0 {
                next_marker(decoder, &mut self.resume, false, |_, _| Ok(()))
            } else {
                decoder.check_cancelled()?;
                crate::mcu_prog::read_marker(&mut decoder.stream, strict)
            };
            let marker = match marker {
                Ok(Marker::RST(_)) if !strict => continue,
                Ok(marker) => marker,
                Err(e)
                    if allow_truncated
                        && e.is_recoverable_eof()
                        && !(pending_sequential && self.inter_scan_markers > 0) =>
                {
                    self.truncated = true;
                    break;
                }
                Err(e) => return Err(e),
            };
            if self.inter_scan_markers == 0 {
                self.scans.last_mut().unwrap().marker_end = decoder.stream_position()?;
            }
            let metadata = !matches!(marker, Marker::SOS | Marker::EOI);
            let final_scan = !decoder.is_progressive && !pending_sequential;
            if decoder.is_progressive {
                decoder.check_progressive_marker(marker, self.scans.len())?;
            } else {
                decoder.check_baseline_marker(marker, final_scan, self.inter_scan_markers)?;
            }
            let result = match marker {
                Marker::EOI => {
                    self.eoi_offset = Some(decoder.stream_position()?);
                    break;
                }
                Marker::SOS if final_scan => {
                    if strict {
                        return Err(DecodeErrors::FormatStatic(
                            crate::mcu::SOS_AFTER_COMPLETE_SCAN,
                        ));
                    }
                    break;
                }
                Marker::APP(_) | Marker::COM if skip_trailer_metadata => {
                    deferred_metadata.get_or_insert(self.resume);
                    decoder.skip_indexed_marker_body()
                }
                Marker::SOS => {
                    // Only EOI confirms a trailer. Replay inter-scan metadata
                    // from its first marker without applying coding tables twice.
                    if let Some(start) = deferred_metadata.take() {
                        decoder.stream.set_position(start)?;
                        loop {
                            match crate::mcu_prog::read_marker(&mut decoder.stream, strict)? {
                                Marker::SOS => break,
                                m @ (Marker::APP(_) | Marker::COM) => decoder.parse_marker_inner(m)?,
                                _ => decoder.skip_indexed_marker_body()?,
                            }
                        }
                    }
                    parse_sos(decoder).and_then(|()| self.add_scan(decoder))
                }
                Marker::DHT => {
                    self.tables_changed = true;
                    decoder.parse_marker_inner(marker)
                }
                Marker::DNL if !decoder.is_progressive && self.inter_scan_markers == 0 => {
                    let skip_dnl = (|| -> Result<(), DecodeErrors> {
                        let length = decoder.stream.get_u16_be_err()?;
                        decoder.stream.skip(usize::from(length).saturating_sub(2))?;
                        Ok(())
                    })();
                    if let Err(error) = skip_dnl {
                        if allow_truncated && error.is_recoverable_eof() {
                            self.terminated = true;
                            self.truncated = true;
                            break;
                        }
                        return Err(error);
                    }
                    self.terminated = true;
                    break;
                }
                Marker::DNL | Marker::DQT | Marker::DRI | Marker::DAC | Marker::COM | Marker::APP(_) => {
                    decoder.parse_marker_inner(marker)
                }
                _ => return Err(DecodeErrors::FormatStatic("Unsupported inter-scan marker")),
            };
            if let Err(error) = result {
                if decoder.is_progressive
                    && marker == Marker::DNL
                    && !strict
                    && !error.is_recoverable_eof()
                    && !matches!(error, DecodeErrors::Cancelled | DecodeErrors::IoErrors(_))
                {
                    break;
                }
                if allow_truncated
                    && error.is_recoverable_eof()
                    && !(pending_sequential && (metadata || self.inter_scan_markers > 0))
                {
                    if !decoder.is_progressive && marker == Marker::SOS {
                        self.terminated = true;
                    }
                    self.truncated = true;
                    break;
                }
                return Err(error);
            }
            self.inter_scan_markers = if metadata { self.inter_scan_markers + 1 } else { 0 };
            self.resume = decoder.stream_position()?;
        }
        if strict && !self.truncated && self.seen[..decoder.components.len()].contains(&false) {
            return Err(DecodeErrors::FormatStatic("Missing component scan"));
        }
        decoder.reassemble_extended_xmp();
        self.end = decoder.stream_position()?;
        Ok(())
    }

    pub(crate) fn commit(&mut self) {
        for scan in &mut self.scans {
            scan.cursor = scan.pending.take().unwrap();
            if scan.cursor.stopped {
                self.eoi_offset = None;
            }
            #[cfg(feature = "arith")]
            if let Some(contexts) = &mut scan.arithmetic {
                contexts.swap(0, 1);
            }
        }
    }

    pub(crate) fn index_bytes(&self) -> usize {
        #[cfg(feature = "arith")]
        let contexts = self.scans.iter().filter(|s| s.arithmetic.is_some()).count()
            * core::mem::size_of::<[ArithmeticContexts; 2]>();
        #[cfg(not(feature = "arith"))]
        let contexts = 0;
        core::mem::size_of::<Self>()
            + contexts
            + self.scans.capacity() * core::mem::size_of::<Scan>()
            + self.tables.len() * core::mem::size_of::<EntropyTables>()
            + self.tables.capacity() * core::mem::size_of::<Box<EntropyTables>>()
    }

    pub(crate) fn decode<T: ZByteReaderTrait>(
        &mut self, decoder: &mut JpegDecoder<T>, stripe: usize,
        output: &mut McuDecodeOutput<'_, '_>,
    ) -> Result<(), DecodeErrors> {
        let scaled = matches!(output, McuDecodeOutput::Scaled(_));
        if self.terminated && !scaled {
            decoder.stream.set_position(self.end)?;
            decoder.fill_remaining_pixels(output, 0);
            return Ok(());
        }
        if stripe == 0 {
            if !scaled {
                decoder.set_upsampling();
            }
            if matches!(
                decoder.info.sample_ratio,
                crate::components::SampleRatios::HV | crate::components::SampleRatios::V
            ) && decoder.input_colorspace.num_components() > 1
                && decoder.options.jpeg_get_out_colorspace().num_components() == 1
            {
                decoder.coeff = 2;
            }
        }
        for ((c, buffer), seen) in decoder.components.iter().zip(&mut self.blocks).zip(self.seen) {
            if !seen && !decoder.is_progressive && !scaled {
                continue;
            }
            buffer.resize(c.width_stride * c.vertical_sample * 8, 0);
            buffer.fill(0);
        }
        #[cfg(feature = "arith")]
        if decoder.is_arithmetic {
            self.advance::<_, crate::bitstream_arith::BitStreamArithmetic>(decoder, stripe, scaled)?;
        } else {
            self.advance::<_, BitStreamHuffman>(decoder, stripe, scaled)?;
        }
        #[cfg(not(feature = "arith"))]
        self.advance::<_, BitStreamHuffman>(decoder, stripe, scaled)?;
        let mut scratch = core::mem::take(&mut decoder.upsampler_scratch);
        let result = decoder.render_progressive_rows(&self.blocks, output, &mut scratch, stripe);
        decoder.upsampler_scratch = scratch;
        if stripe + 1 == decoder.mcu_y {
            decoder.stream.set_position(self.end)?;
        }
        result
    }

    fn advance<T: ZByteReaderTrait, B: BitStream>(
        &mut self, decoder: &mut JpegDecoder<T>, stripe: usize, scaled: bool,
    ) -> Result<(), DecodeErrors> {
        let last = self.scans.len() - 1;
        let mut stop_remaining = false;
        for (i, scan) in self.scans.iter_mut().enumerate() {
            decoder.check_cancelled()?;
            if scan.cursor.stopped || stop_remaining {
                if !decoder.is_progressive && !scaled {
                    for &k in &scan.sos.z_order[..usize::from(scan.sos.num_scans)] {
                        self.blocks[k].clear();
                    }
                }
                let mut cursor = scan.cursor;
                cursor.stopped = true;
                scan.pending = Some(cursor);
                continue;
            }
            let partial = self.truncated && i == last;
            let mut stopped = false;
            decoder.stream.set_position(scan.cursor.position)?;
            decoder.apply_sos(scan.sos);
            decoder.restart_interval = scan.restart;
            decoder.todo = scan.cursor.todo;
            for (component, &prediction) in
                decoder.components.iter_mut().zip(&scan.cursor.predictions)
            {
                (component.dc_pred, component.dc_diff) = prediction;
            }
            let mut entropy =
                B::new_progressive(scan.sos.succ_low, scan.sos.spec_start, scan.sos.spec_end);
            entropy.set_strict(decoder.options.strict_mode());
            entropy.restore_snapshot(scan.cursor.entropy);
            #[cfg(feature = "arith")]
            if let Some(contexts) = &scan.arithmetic {
                decoder.entropy_tables.dc_arithmetic = contexts[0].dc;
                decoder.entropy_tables.ac_arithmetic = contexts[0].ac;
            }
            let lenient = !decoder.options.strict_mode();
            let tables = self.tables.get_mut(scan.table_bank).map(Box::as_mut);
            if decoder.is_progressive {
                match decoder.parse_progressive_rows(
                    &mut entropy,
                    &mut self.blocks,
                    None,
                    false,
                    &mut ScanRows {
                        stripe: Some(stripe),
                        tables,
                    },
                ) {
                    Err(DecodeErrors::Cancelled) => return Err(DecodeErrors::Cancelled),
                    Err(DecodeErrors::IoErrors(io)) if !io.is_recoverable_eof() => {
                        return Err(DecodeErrors::IoErrors(io));
                    }
                    Err(_) if lenient => {
                        stopped = true;
                        stop_remaining = true;
                    }
                    result => result?,
                }
            } else {
                match decoder.decode_sequential_strip(
                    &mut entropy,
                    &mut self.blocks,
                    stripe,
                    tables,
                ) {
                    Err(e)
                        if (partial
                            && (e.is_recoverable_eof()
                                || matches!(
                                    e,
                                    DecodeErrors::Format(_)
                                        | DecodeErrors::FormatStatic(_)
                                        | DecodeErrors::HuffmanDecode(_)
                                        | DecodeErrors::ArithmeticDecode(_)
                                ) && decoder.stream.eof()?))
                            || (lenient
                                && (entropy.marker().is_some()
                                    || entropy.consumed_marker_padding())
                                && matches!(
                                    e,
                                    DecodeErrors::Format(_)
                                        | DecodeErrors::FormatStatic(_)
                                        | DecodeErrors::HuffmanDecode(_)
                                        | DecodeErrors::ArithmeticDecode(_)
                                )) =>
                    {
                        if !scaled {
                            for &k in &scan.sos.z_order[..usize::from(scan.sos.num_scans)] {
                                self.blocks[k].clear();
                            }
                        }
                        stopped = true;
                    }
                    result => result?,
                }
            }
            if !lenient && (entropy.consumed_marker_padding() || entropy.consumed_past_end()) {
                return Err(DecodeErrors::ExhaustedData);
            }
            if !lenient && !partial && stripe + 1 == decoder.mcu_y {
                crate::mcu_prog::get_marker(&mut decoder.stream, &mut entropy, true)?;
                if decoder.stream_position()? != scan.marker_end {
                    return Err(DecodeErrors::FormatStatic("Unexpected marker at scan end"));
                }
            }
            if !partial && !decoder.is_progressive && entropy.consumed_past_end() {
                return Err(DecodeErrors::ExhaustedData);
            }
            #[cfg(feature = "arith")]
            if let Some(contexts) = &mut scan.arithmetic {
                contexts[1] = ArithmeticContexts {
                    dc: decoder.entropy_tables.dc_arithmetic,
                    ac: decoder.entropy_tables.ac_arithmetic,
                };
            }
            let predictions = core::array::from_fn(|i| {
                decoder
                    .components
                    .get(i)
                    .map_or((0, 0), |c| (c.dc_pred, c.dc_diff))
            });
            scan.pending = Some(ScanCursor {
                stopped,
                position: decoder.stream_position()?,
                todo: decoder.todo,
                predictions,
                entropy: entropy.snapshot_state(),
            });
        }
        Ok(())
    }
}

impl<T: ZByteReaderTrait> JpegDecoder<T> {
    fn decode_sequential_strip<B: BitStream>(
        &mut self, entropy: &mut B, blocks: &mut [Vec<i16>; MAX_COMPONENTS], stripe: usize,
        mut tables: Option<&mut EntropyTables>,
    ) -> Result<(), DecodeErrors> {
        let single = self.num_scans == 1;
        let c = &self.components[self.z_order[0]];
        let (width, height, rows) = if single {
            (
                (usize::from(self.width()) * c.horizontal_sample).div_ceil(self.h_max * 8),
                (usize::from(self.height()) * c.vertical_sample).div_ceil(self.v_max * 8),
                c.vertical_sample,
            )
        } else {
            (self.mcu_x, self.mcu_y, 1)
        };
        let base = stripe * rows;
        for y in base..(base + rows).min(height) {
            if entropy.consumed_past_end() {
                return Err(DecodeErrors::ExhaustedData);
            }
            self.check_cancelled()?;
            for x in 0..width {
                for &k in &self.z_order[..usize::from(self.num_scans)] {
                    let c = &mut self.components[k];
                    let (dc, ac) = B::get_dc_ac_tables(
                        tables.as_deref_mut().unwrap_or(&mut self.entropy_tables),
                        c.dc_huff_table,
                        c.ac_huff_table,
                    )?;
                    let (h, v) =
                        if single { (1, 1) } else { (c.horizontal_sample, c.vertical_sample) };
                    for dy in 0..v {
                        for dx in 0..h {
                            let mut block = [0; 64];
                            entropy.decode_mcu_block(
                                &mut self.stream,
                                dc,
                                ac,
                                &[1; 64],
                                &mut block,
                                &mut c.dc_pred,
                                &mut c.dc_diff,
                            )?;
                            let offset =
                                64 * (((y - base) * v + dy) * (c.width_stride / 8) + x * h + dx);
                            for (dest, value) in
                                blocks[k][offset..offset + 64].iter_mut().zip(block)
                            {
                                *dest = i16::try_from(value).map_err(|_| {
                                    DecodeErrors::FormatStatic(
                                        "Sequential coefficient out of range",
                                    )
                                })?;
                            }
                        }
                    }
                }
                self.finish_progressive_mcu(entropy, y * width + x + 1, y + 1 < height || x + 1 < width)?;
            }
        }
        self.check_marker_padding(entropy)
    }
}
