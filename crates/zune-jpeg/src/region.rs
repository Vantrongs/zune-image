//! Random access to single-scan sequential JPEGs.

use alloc::format;
use alloc::vec::Vec;
use core::mem::size_of;
use core::ops::Range;

use zune_core::bytestream::ZByteReaderTrait;
use zune_core::colorspace::ColorSpace;

use crate::bitstream::{BitStream, BitStreamHuffman, SequentialBits};
use crate::decoder::MAX_COMPONENTS;
use crate::errors::DecodeErrors;
use crate::idct::scalar::scaled_dc_sample;
use crate::misc::{setup_component_params, SOFMarkers};
use crate::scaled::{component_block_size, ScaledOutput};
use crate::{JpegDecoder, JpegScale};

const MIN_COLUMN_INTERVAL: usize = 32;
const MAX_SPARSE_BYTES: usize = 2 * 1024 * 1024;

#[derive(Clone, Copy)]
struct Checkpoint {
    position: usize,
    bits: SequentialBits,
}

struct SparseIndex {
    column_interval: usize,
    max_entries: usize,
    entries: Vec<Checkpoint>,
    // Store one predictor per actual component without padding each checkpoint.
    predictions: Vec<i32>,
}

impl SparseIndex {
    fn new(columns: usize, rows: usize, components: usize, deferred: bool) -> Self {
        let checkpoint_bytes = size_of::<Checkpoint>() + components * size_of::<i32>();
        // At most 8192 coded rows fit the JPEG height field, so each row fits
        // at least one checkpoint even at the largest supported component count.
        let per_row = MAX_SPARSE_BYTES / checkpoint_bytes / rows;
        let column_interval = columns.div_ceil(per_row).max(MIN_COLUMN_INTERVAL);
        let count = rows * columns.div_ceil(column_interval);
        Self {
            column_interval,
            max_entries: count,
            entries: Vec::with_capacity(if deferred { 0 } else { count }),
            predictions: Vec::with_capacity(if deferred { 0 } else { count * components }),
        }
    }

    fn push(&mut self, checkpoint: Checkpoint, predictions: &[i32]) {
        let n = self.entries.len();
        if n == self.entries.capacity() {
            let capacity = (2 * n).max(1).min(self.max_entries);
            self.entries.reserve_exact(capacity - n);
            self.predictions
                .reserve_exact((capacity - n) * predictions.len());
        }
        self.entries.push(checkpoint);
        self.predictions.extend_from_slice(predictions);
    }

    fn next_ordinal(&self, width: usize) -> usize {
        let per_row = width.div_ceil(self.column_interval);
        self.entries.len() / per_row * width + self.entries.len() % per_row * self.column_interval
    }

    fn allocation_bytes(&self) -> usize {
        self.entries.capacity() * size_of::<Checkpoint>()
            + self.predictions.capacity() * size_of::<i32>()
    }
}

enum Offsets {
    Small(Vec<u32>),
    Large(Vec<usize>),
}

impl Offsets {
    fn push(&mut self, pos: usize) {
        match self {
            Self::Small(offsets) => {
                if let Ok(offset) = u32::try_from(pos) {
                    offsets.push(offset);
                } else {
                    let mut wide: Vec<_> = offsets.iter().map(|&offset| offset as usize).collect();
                    wide.push(pos);
                    *self = Self::Large(wide);
                }
            }
            Self::Large(offsets) => offsets.push(pos),
        }
    }

    fn compact(&mut self) {
        match self {
            Self::Small(v) => v.shrink_to_fit(),
            Self::Large(v) => v.shrink_to_fit(),
        }
    }

    fn get(&self, index: usize) -> usize {
        match self {
            Self::Small(offsets) => offsets[index] as usize,
            Self::Large(offsets) => offsets[index],
        }
    }
}

enum Index {
    Restarts(Offsets),
    Sparse(SparseIndex),
}

/// A seek index validated through EOI by [`JpegDecoder::into_indexed`].
/// The source must stay unchanged. Request crops at any scale and in any order.
pub struct IndexedJpeg<T>(RegionDecoder<T, false>);

/// On-demand random access to a single-scan baseline JPEG on an immutable source.
/// Construction checks the headers. With restart intervals it also checks byte
/// stuffing, restart order and count, and parses the trailer through EOI. A crop
/// validates the complete entropy of each interval it touches, including halos.
/// Without restarts a crop validates the entropy prefix up to its last needed
/// MCU. Later crops can resume that frontier or seek back to sparse checkpoints.
/// A successful crop makes no assertion about still-unvisited entropy.
pub struct LazyIndexedJpeg<T>(RegionDecoder<T, true>);

struct RegionDecoder<T, const DEFERRED: bool> {
    decoder: JpegDecoder<T>,
    index: Index,
    frontier: Option<Frontier>,
}

struct Frontier {
    next: usize,
    checkpoint: Checkpoint,
    predictions: [i32; MAX_COMPONENTS],
}

type Emit<'a> = dyn FnMut(usize, &[u8]) -> Result<(), DecodeErrors> + 'a;

enum StripeSink<'a> {
    Packed {
        out: &'a mut [u8],
        written: usize,
    },
    Callback {
        emit: &'a mut Emit<'a>,
        stripe: Vec<u8>,
    },
}

impl<'a> StripeSink<'a> {
    fn packed(out: &'a mut [u8]) -> Self {
        Self::Packed { out, written: 0 }
    }

    fn callback(emit: &'a mut Emit<'a>) -> Self {
        Self::Callback {
            emit,
            stripe: Vec::new(),
        }
    }

    fn check_size(&self, stride: usize, rows: usize) -> Result<(), DecodeErrors> {
        if let Self::Packed { out, .. } = self {
            let len = stride.checked_mul(rows).ok_or(SIZE_ERROR)?;
            if out.len() < len {
                return Err(DecodeErrors::TooSmallOutput(len, out.len()));
            }
        }
        Ok(())
    }

    fn pack<T: ZByteReaderTrait>(
        &mut self, target: &mut ScaledOutput, d: &JpegDecoder<T>, rows: Range<usize>, stride: usize,
    ) -> Result<(), DecodeErrors> {
        if rows.is_empty() {
            return Ok(());
        }
        let bytes = rows.len() * stride;
        match self {
            Self::Packed { out, written } => {
                let start = *written;
                *written += bytes;
                target.pack(d, &mut out[start..*written], rows.start, stride)
            }
            Self::Callback { emit, stripe } => {
                stripe.resize(bytes, 0);
                target.pack(d, stripe, rows.start, stride)?;
                emit(rows.start, stripe)
            }
        }
    }

    fn discard(&mut self) {
        if let Self::Packed { out, written } = self {
            out[..*written].fill(0);
        }
    }
}

impl<T: ZByteReaderTrait> JpegDecoder<T> {
    /// Skip APP and COM payloads after the last entropy scan during indexed decoding.
    /// By default, indexed readers parse and retain trailer metadata. When enabled,
    /// they validate the framing of these segments through EOI. Coding-table
    /// markers, pre-scan metadata, and sequential decoding use the usual parsers.
    pub fn set_skip_indexed_trailer_metadata(&mut self, skip: bool) {
        self.skip_indexed_trailer_metadata = skip;
    }

    pub(crate) fn read_index_headers(&mut self) -> Result<(), DecodeErrors> {
        if self.skipped_header_bytes {
            return Err(Self::EXTRA_HEADER_BYTES);
        }
        if self.headers_decoded {
            // Lenient header parsing may have substituted MultiBand.
            self.resolve_input_colorspace(true)?;
        } else {
            let options = self.options;
            self.options = options.set_strict_mode(true);
            let headers = self.decode_headers();
            self.options = options;
            headers?;
        }
        Ok(())
    }

    pub(crate) fn validated_first_scan(&self) -> Result<&[usize], DecodeErrors> {
        // A previous decode may have advanced past the first scan or parsed it leniently.
        let sos = &self.scan_state.as_ref().unwrap().sos_snapshot;
        let scan = &sos.z_order[..usize::from(sos.num_scans)];
        crate::headers::validate_strict_sos(
            self,
            scan,
            sos.spec_start,
            sos.spec_end,
            sos.succ_high,
            sos.succ_low,
        )?;
        Ok(scan)
    }

    /// Read the headers and check whether the first scan supports indexed decoding.
    /// Leaves the decoder available for indexed or sequential decoding with its
    /// configured options. Index construction still validates the entropy and trailer.
    pub fn can_index(&mut self) -> Result<bool, DecodeErrors> {
        self.read_index_headers()?;
        let start = self.scan_state.as_deref().unwrap();
        if self.info.sof != SOFMarkers::BaselineDct || start.scan_start_expects_dnl {
            return Ok(false);
        }
        let sos = &start.sos_snapshot;
        let scan = self.validated_first_scan()?;
        if scan.len() != self.components.len() {
            return Ok(false);
        }
        let header = &start.header_snapshot;
        for c in &self.components {
            if header.qt_tables[usize::from(c.quantization_table_number)].is_none() {
                return Err(DecodeErrors::DqtError(format!(
                    "No quantization table for component {:?}",
                    c.component_id
                )));
            }
        }
        // A single-component scan always codes one block per MCU.
        if self.components.len() > 1 {
            let first = &self.components[0];
            let luma = self.options.jpeg_get_out_colorspace() == ColorSpace::Luma;
            if self.components.iter().any(|c| {
                c.horizontal_sample > 2
                    || c.vertical_sample > 2
                    || (luma
                        && (c.horizontal_sample > first.horizontal_sample
                            || c.vertical_sample > first.vertical_sample))
            }) {
                return Ok(false);
            }
        }
        if self.options.jpeg_get_max_scans() == 0 {
            return Err(DecodeErrors::FormatStatic(
                "Indexed scan exceeds the configured scan limit",
            ));
        }
        // setup_component_params supplies standard Huffman tables in slots 0 and 1.
        for &i in scan {
            for (slot, offset, kind) in [
                (sos.dc_huff_tables[i], 0, "DC"),
                (sos.ac_huff_tables[i], MAX_COMPONENTS, "AC"),
            ] {
                if slot >= MAX_COMPONENTS
                    || (slot > 1 && header.huffman_slots & (1 << (offset + slot)) == 0)
                {
                    return Err(DecodeErrors::Format(format!(
                        "Missing {kind} Huffman table at index {slot}"
                    )));
                }
            }
        }
        Ok(true)
    }

    /// Validate the complete entropy stream and build a reusable MCU index.
    /// The validation pass honors cancellation and always checks entropy strictly,
    /// including every component, restart sequence, padding and final scan marker.
    ///
    /// Restart-coded scans store the byte position after each restart marker and
    /// at scan start. A row seeks at most one interval minus one MCU before the
    /// reconstruction window. Other scans save the bit cursor and DC predictors
    /// every 32 columns of each coded MCU row, increasing that interval when
    /// necessary to keep the sparse index within 2 MiB. This pass skips IDCT.
    ///
    /// Returns `Ok(None)` for unsupported layouts, including progressive,
    /// multi-scan, deferred-height, color sampling factors above 2, and Luma
    /// output when the first component is subsampled. Arithmetic-coded DCT
    /// scans return `Ok(None)` with the `arith` feature and a header decode
    /// error otherwise. Use [`Self::can_index`] before consuming the decoder
    /// when sequential decoding is needed for unsupported layouts.
    pub fn into_indexed(self) -> Result<Option<IndexedJpeg<T>>, DecodeErrors> {
        self.build_index(None, None)
    }

    /// Build an index with an additional borrowed cancellation check polled
    /// at the configured MCU interval during entropy validation.
    pub fn into_indexed_with_poll(
        self, is_cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<IndexedJpeg<T>>, DecodeErrors> {
        self.build_index(None, Some(is_cancelled))
    }

    /// Build the same validated index as [`Self::into_indexed`] and write a
    /// complete packed frame at `scale` during that single entropy pass.
    /// Size `out` with [`Self::scaled_output_buffer_size`] after reading headers.
    /// Extra bytes stay untouched. On error, any written prefix is cleared.
    pub fn into_indexed_with_scaled_output(
        self, scale: JpegScale, out: &mut [u8],
    ) -> Result<Option<IndexedJpeg<T>>, DecodeErrors> {
        self.build_index(Some((scale, StripeSink::packed(out))), None)
    }

    /// Like [`Self::into_indexed_with_scaled_output`] with an additional
    /// borrowed cancellation check polled at the configured MCU interval.
    pub fn into_indexed_with_scaled_output_with_poll(
        self, scale: JpegScale, out: &mut [u8], is_cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<IndexedJpeg<T>>, DecodeErrors> {
        self.build_index(Some((scale, StripeSink::packed(out))), Some(is_cancelled))
    }

    /// Emit tightly packed stripes at `scale` during strict validation. The
    /// callback receives the absolute first output row and complete consecutive
    /// rows. Publish output only on successful return, after trailer validation.
    /// Callback errors abort construction. Supports full and reduced scales.
    pub fn into_indexed_with_stripes(
        self, scale: JpegScale, mut emit: impl FnMut(usize, &[u8]) -> Result<(), DecodeErrors>,
    ) -> Result<Option<IndexedJpeg<T>>, DecodeErrors> {
        self.build_index(Some((scale, StripeSink::callback(&mut emit))), None)
    }

    /// Build an on-demand region reader. See [`LazyIndexedJpeg`] for exactly
    /// which data has been validated when this method or a crop returns.
    /// Unsupported layouts return `Ok(None)` as in [`Self::into_indexed`].
    pub fn into_lazy_indexed(self) -> Result<Option<LazyIndexedJpeg<T>>, DecodeErrors> {
        let Some(mut region) = self.prepare_index::<true>()? else {
            return Ok(None);
        };
        let d = &mut region.decoder;
        let mut pos = d.stream_position()?;
        match &mut region.index {
            Index::Restarts(offsets) => {
                let expected = (d.mcu_x * d.mcu_y - 1) / d.restart_interval;
                let mut count = 0;
                offsets.push(pos);
                let marker = crate::strip::next_marker(d, &mut pos, true, |number, after| {
                    if count >= expected || usize::from(number) != count % 8 {
                        return Err(DecodeErrors::FormatStatic(
                            "Unexpected indexed restart marker",
                        ));
                    }
                    offsets.push(after);
                    count += 1;
                    Ok(())
                })?;
                if count != expected {
                    return Err(DecodeErrors::FormatStatic("Missing indexed restart marker"));
                }
                d.finish_indexed_marker(marker, &mut BitStreamHuffman::new())?;
                offsets.compact();
            }
            Index::Sparse(_) => {
                region.frontier = Some(Frontier {
                    next: 0,
                    checkpoint: Checkpoint {
                        position: pos,
                        bits: BitStreamHuffman::new().sequential_bits(),
                    },
                    predictions: [0; MAX_COMPONENTS],
                });
            }
        }
        Ok(Some(LazyIndexedJpeg(region)))
    }

    fn build_index(
        self, mut overview: Option<(JpegScale, StripeSink<'_>)>, poll: Option<&dyn Fn() -> bool>,
    ) -> Result<Option<IndexedJpeg<T>>, DecodeErrors> {
        let Some(mut indexed) = self.prepare_index::<false>()? else {
            return Ok(None);
        };
        if let Err(e) = indexed.validate(&mut overview, poll) {
            if let Some((_, sink)) = &mut overview {
                sink.discard();
            }
            return Err(e);
        }
        Ok(Some(IndexedJpeg(indexed)))
    }

    pub(crate) fn release_reconstruction_buffers(&mut self) {
        self.upsampler_scratch = Vec::new();
        for c in &mut self.components {
            c.raw_coeff = Vec::new();
            c.upsample_dest = Vec::new();
            c.row_up = Vec::new();
            c.row = Vec::new();
            c.first_row_upsample_dest = Vec::new();
        }
    }

    fn prepare_index<const DEFERRED: bool>(
        mut self,
    ) -> Result<Option<RegionDecoder<T, DEFERRED>>, DecodeErrors> {
        if !self.can_index()? {
            return Ok(None);
        }
        self.options = self.options.set_strict_mode(true);
        self.abort_raw_pull_sequence();
        self.abort_scanline_sequence();
        self.abort_scaled_sequence();
        self.clear_scan_checkpoints();
        self.prepare_for_scan_decode()?;
        setup_component_params(&mut self)?;
        if self.num_scans == 1 && self.is_interleaved {
            self.reset_params();
            setup_component_params(&mut self)?;
        }
        self.release_indexed_header_storage();
        // Indexed reconstruction owns its cropped planes, even after a full-width decode.
        self.release_reconstruction_buffers();
        let index = if self.restart_interval == 0 {
            Index::Sparse(SparseIndex::new(
                self.mcu_x,
                self.mcu_y,
                self.components.len(),
                DEFERRED,
            ))
        } else {
            Index::Restarts(Offsets::Small(Vec::new()))
        };
        Ok(Some(RegionDecoder {
            decoder: self,
            index,
            frontier: None,
        }))
    }

    fn region_cursor(
        &mut self, stream: &BitStreamHuffman, next: usize,
    ) -> Result<Frontier, DecodeErrors> {
        let mut predictions = [0; MAX_COMPONENTS];
        for (dc, c) in predictions.iter_mut().zip(&self.components) {
            *dc = c.dc_pred;
        }
        Ok(Frontier {
            next,
            predictions,
            checkpoint: Checkpoint {
                position: self.stream_position()?,
                bits: stream.sequential_bits(),
            },
        })
    }

    // The target, when present, uses crop-local MCU columns and coded MCU rows.
    fn indexed_mcu(
        &mut self, stream: &mut BitStreamHuffman, ordinal: usize,
        mut output: Option<(&mut ScaledOutput, usize, usize)>,
    ) -> Result<(), DecodeErrors> {
        for &k in &self.z_order[..usize::from(self.num_scans)] {
            let c = &mut self.components[k];
            let (dc, ac) = BitStreamHuffman::get_dc_ac_tables(
                &mut self.entropy_tables,
                c.dc_huff_table,
                c.ac_huff_table,
            )?;
            let Some((ref mut target, col, row)) = output else {
                for _ in 0..c.vertical_sample * c.horizontal_sample {
                    stream.skip_sequential_block(&mut self.stream, dc, ac, &mut c.dc_pred)?;
                }
                continue;
            };
            for dy in 0..c.vertical_sample {
                for dx in 0..c.horizontal_sample {
                    let x = col * c.horizontal_sample + dx;
                    let y = row * c.vertical_sample + dy;
                    if let Some(sample) = target.dc_sample_mut(k, x, y)? {
                        stream.decode_dc_only_block(&mut self.stream, dc, ac, &mut c.dc_pred)?;
                        *sample = scaled_dc_sample(c.dc_pred.wrapping_mul(c.quantization_table[0]));
                        continue;
                    }
                    let mut block = [0; 64];
                    stream.decode_mcu_block(
                        &mut self.stream,
                        dc,
                        ac,
                        &c.quantization_table,
                        &mut block,
                        &mut c.dc_pred,
                        &mut c.dc_diff,
                    )?;
                    target.write_block(k, x, y, &block)?;
                }
            }
        }
        self.check_marker_padding(stream)?;
        if stream.consumed_past_end() {
            return Err(DecodeErrors::ExhaustedData);
        }
        if self.restart_interval != 0 {
            self.todo -= 1;
            if self.todo == 0 {
                self.consume_due_restart(
                    stream,
                    ordinal + 1,
                    ordinal + 1 < self.mcu_x * self.mcu_y,
                )?;
            }
        }
        Ok(())
    }
}

impl<T: ZByteReaderTrait> RegionDecoder<T, false> {
    fn validate(
        &mut self, overview: &mut Option<(JpegScale, StripeSink<'_>)>,
        poll: Option<&dyn Fn() -> bool>,
    ) -> Result<(), DecodeErrors> {
        let d = &mut self.decoder;
        let mut stream = BitStreamHuffman::new();
        stream.set_strict(true);
        let mut overview = if let Some((scale, out)) = overview {
            let scale = *scale;
            let (width, height) = d.scaled_dimensions(scale).ok_or(SIZE_ERROR)?;
            let stride = width
                .checked_mul(d.options.jpeg_get_out_colorspace().num_components())
                .filter(|&n| n != 0)
                .ok_or(SIZE_ERROR)?;
            out.check_size(stride, height)?;
            Some((ScaledOutput::new(d, scale, true)?, out, height, stride))
        } else {
            None
        };
        let mut next_row = 0;
        let mut cancel = d.cancel_debounced(1);
        for row in 0..d.mcu_y {
            if let Some((target, ..)) = &mut overview {
                target.select_stripe(row, false);
            }
            let mut next_checkpoint = 0;
            for col in 0..d.mcu_x {
                if cancel.is_cancelled_with_poll(poll) {
                    return Err(DecodeErrors::Cancelled);
                }
                let ordinal = row * d.mcu_x + col;
                match &mut self.index {
                    Index::Restarts(offsets) if d.todo == d.restart_interval => {
                        offsets.push(d.stream_position()?);
                    }
                    Index::Sparse(s) if col == next_checkpoint => {
                        next_checkpoint += s.column_interval;
                        let cursor = d.region_cursor(&stream, ordinal)?;
                        s.push(cursor.checkpoint, &cursor.predictions[..d.components.len()]);
                    }
                    _ => {}
                }
                let output = overview.as_mut().map(|(target, ..)| (target, col, row));
                d.indexed_mcu(&mut stream, ordinal, output)?;
            }
            if let Some((target, out, height, stride)) = &mut overview {
                let ready = target.ready_rows(*height);
                out.pack(target, d, next_row..ready, *stride)?;
                next_row = ready;
            }
        }
        d.finish_indexed_scan(&mut stream)?;
        if let Index::Restarts(offsets) = &mut self.index {
            offsets.compact();
        }
        Ok(())
    }
}

macro_rules! region_methods {
    () => {
        /// Heap bytes retained by parsed metadata. Includes trailer metadata by default.
        /// See [`JpegDecoder::set_skip_indexed_trailer_metadata`].
        #[must_use]
        pub fn metadata_bytes(&self) -> usize {
            self.0.decoder.metadata_bytes()
        }

        /// Number of coded MCU columns and rows, independent of output scale.
        #[must_use]
        pub fn mcu_dimensions(&self) -> (usize, usize) {
            (self.0.decoder.mcu_x, self.0.decoder.mcu_y)
        }

        /// Pixel width and height of a coded MCU at this output scale. Clip the
        /// right and bottom edges to [`Self::dimensions`] when sizing a crop.
        #[must_use]
        pub fn mcu_size(&self, scale: JpegScale) -> (usize, usize) {
            self.0.mcu_size(scale)
        }

        /// Colorspace of the packed pixels, as resolved from the options and headers.
        #[must_use]
        pub fn output_colorspace(&self) -> ColorSpace {
            self.0.decoder.options.jpeg_get_out_colorspace()
        }

        /// Packed output dimensions at the requested scale.
        #[must_use]
        pub fn dimensions(&self, scale: JpegScale) -> (usize, usize) {
            self.0.decoder.scaled_dimensions(scale).unwrap()
        }

        /// Decode half-open ranges in coded MCU coordinates, clipping the last MCU
        /// to the image edge. Output is tightly packed in the configured colorspace.
        /// Returns the number of entropy MCUs visited, including seek prefixes and
        /// any upsampling neighbors. On error the written prefix is cleared. Bytes
        /// beyond the requested region are untouched.
        pub fn decode_mcu_region_into(
            &mut self, scale: JpegScale, columns: Range<usize>, rows: Range<usize>, out: &mut [u8],
        ) -> Result<usize, DecodeErrors> {
            let (x, y) = self.mcu_pixels(scale, columns, rows)?;
            self.decode_region_into(scale, x, y, out)
        }

        /// Stream a half-open rectangle in coded MCU coordinates at `scale`.
        /// Each callback receives the absolute first scaled row and tightly packed
        /// consecutive rows, clipped to the image. Cropped planes and interpolation
        /// neighbors persist across callbacks. Returns the number of entropy MCUs
        /// visited. Publish stripes only on success. A callback error stops the read.
        pub fn decode_mcu_region_stripes(
            &mut self, scale: JpegScale, columns: Range<usize>, rows: Range<usize>,
            emit: impl FnMut(usize, &[u8]) -> Result<(), DecodeErrors>,
        ) -> Result<usize, DecodeErrors> {
            self.mcu_region_stripes(scale, columns, rows, None, emit)
        }

        /// Like [`Self::decode_mcu_region_stripes`] with a borrowed cancellation
        /// check polled at the configured MCU interval, including during seek prefixes.
        pub fn decode_mcu_region_stripes_with_poll<F>(
            &mut self, scale: JpegScale, columns: Range<usize>, rows: Range<usize>,
            cancelled: &dyn Fn() -> bool, emit: F,
        ) -> Result<usize, DecodeErrors>
        where
            F: FnMut(usize, &[u8]) -> Result<(), DecodeErrors>,
        {
            self.mcu_region_stripes(scale, columns, rows, Some(cancelled), emit)
        }

        fn mcu_region_stripes(
            &mut self, scale: JpegScale, columns: Range<usize>, rows: Range<usize>,
            poll: Option<&dyn Fn() -> bool>,
            mut emit: impl FnMut(usize, &[u8]) -> Result<(), DecodeErrors>,
        ) -> Result<usize, DecodeErrors> {
            let (x, y) = self.mcu_pixels(scale, columns, rows)?;
            self.0
                .decode_region(scale, x, y, &mut StripeSink::callback(&mut emit), poll)
        }

        fn mcu_pixels(
            &self, scale: JpegScale, columns: Range<usize>, rows: Range<usize>,
        ) -> Result<(Range<usize>, Range<usize>), DecodeErrors> {
            let (nx, ny) = self.mcu_dimensions();
            if columns.is_empty() || rows.is_empty() || columns.end > nx || rows.end > ny {
                return Err(DecodeErrors::FormatStatic("Invalid coded MCU region"));
            }
            let (w, h) = self.dimensions(scale);
            let (dx, dy) = self.mcu_size(scale);
            Ok((
                columns.start * dx..(columns.end * dx).min(w),
                rows.start * dy..(rows.end * dy).min(h),
            ))
        }

        /// Decode an exact rectangle in scaled pixel coordinates. Both ranges must
        /// be nonempty and inside [`Self::dimensions`]. The buffer and work count
        /// have the same contract as [`Self::decode_mcu_region_into`].
        pub fn decode_region_into(
            &mut self, scale: JpegScale, columns: Range<usize>, rows: Range<usize>, out: &mut [u8],
        ) -> Result<usize, DecodeErrors> {
            self.0.packed_region(scale, columns, rows, out, None)
        }

        /// Like [`Self::decode_region_into`] with an additional borrowed cancellation
        /// check polled at the configured MCU interval, including during seek prefixes.
        /// On error the written prefix is cleared. After cancellation the index can be reused.
        pub fn decode_region_into_with_poll(
            &mut self, scale: JpegScale, columns: Range<usize>, rows: Range<usize>, out: &mut [u8],
            is_cancelled: &dyn Fn() -> bool,
        ) -> Result<usize, DecodeErrors> {
            self.0
                .packed_region(scale, columns, rows, out, Some(is_cancelled))
        }
    };
}

impl<T: ZByteReaderTrait> IndexedJpeg<T> {
    region_methods!();

    /// Retained entropy-index allocation, excluding the source and decoder.
    #[must_use]
    pub fn index_bytes(&self) -> usize {
        self.0.index_bytes()
    }

    /// Byte offset immediately after the validated EOI.
    #[must_use]
    pub fn eoi_offset(&self) -> usize {
        self.0.decoder.eoi_offset().unwrap()
    }
}

impl<T: ZByteReaderTrait> LazyIndexedJpeg<T> {
    region_methods!();

    /// Offset just after EOI once the trailer has been parsed.
    #[must_use]
    pub fn eoi_offset(&self) -> Option<usize> {
        self.0.decoder.eoi_offset()
    }

    /// Retained heap bytes for entropy checkpoints or restart offsets.
    #[must_use]
    pub fn checkpoint_bytes(&self) -> usize {
        self.0.index_bytes()
    }
}

impl<T: ZByteReaderTrait, const DEFERRED: bool> RegionDecoder<T, DEFERRED> {
    fn index_bytes(&self) -> usize {
        match &self.index {
            Index::Restarts(Offsets::Small(v)) => v.capacity() * size_of::<u32>(),
            Index::Restarts(Offsets::Large(v)) => v.capacity() * size_of::<usize>(),
            Index::Sparse(s) => s.allocation_bytes(),
        }
    }

    fn mcu_size(&self, scale: JpegScale) -> (usize, usize) {
        let side = 8 * scale.numerator() / scale.denominator();
        (self.decoder.h_max * side, self.decoder.v_max * side)
    }

    fn seek(
        &mut self, row: usize, col: usize, continuation: Option<(usize, BitStreamHuffman)>,
    ) -> Result<(usize, BitStreamHuffman), DecodeErrors> {
        let d = &mut self.decoder;
        let ordinal = row * d.mcu_x + col;
        let (start, pos, predictions, stream) = match &self.index {
            Index::Restarts(offsets) => {
                let interval = d.restart_interval;
                let group = ordinal / interval;
                let mut stream = BitStreamHuffman::new();
                stream.set_strict(true);
                (
                    group * interval,
                    offsets.get(group),
                    &[0; MAX_COMPONENTS][..],
                    stream,
                )
            }
            Index::Sparse(s) => {
                let group = col / s.column_interval;
                let i = row * d.mcu_x.div_ceil(s.column_interval) + group;
                let indexed_start = row * d.mcu_x + group * s.column_interval;
                let frontier = self.frontier.as_ref().filter(|f| {
                    f.next <= ordinal && (f.next >= indexed_start || i >= s.entries.len())
                });
                let (start, entry, predictions) = if let Some(f) = frontier {
                    (f.next, &f.checkpoint, f.predictions.as_slice())
                } else {
                    let components = d.components.len();
                    (
                        indexed_start,
                        &s.entries[i],
                        &s.predictions[i * components..(i + 1) * components],
                    )
                };
                (
                    start,
                    entry.position,
                    predictions,
                    BitStreamHuffman::from_sequential_bits(entry.bits),
                )
            }
        };
        // A wide crop or a long restart interval can leave the live cursor
        // closer than the index, including exactly at the next requested MCU.
        if let Some((next, live)) = continuation {
            if next >= start {
                return Ok((next, live));
            }
        }
        d.todo = d.restart_interval;
        if d.stream_position()? != pos {
            d.stream.set_position(pos)?;
        }
        for (c, &pred) in d.components.iter_mut().zip(predictions) {
            c.dc_pred = pred;
        }
        Ok((start, stream))
    }

    fn packed_region(
        &mut self, scale: JpegScale, columns: Range<usize>, rows: Range<usize>, out: &mut [u8],
        poll: Option<&dyn Fn() -> bool>,
    ) -> Result<usize, DecodeErrors> {
        let mut sink = StripeSink::packed(out);
        let result = self.decode_region(scale, columns, rows, &mut sink, poll);
        if result.is_err() {
            sink.discard();
        }
        result
    }

    fn reconstruction_window(
        &self, scale: JpegScale, columns: &Range<usize>, rows: &Range<usize>,
        (width, height): (usize, usize),
    ) -> (Range<usize>, Range<usize>) {
        let d = &self.decoder;
        let side = 8 * scale.numerator() / scale.denominator();
        let (dx, dy) = self.mcu_size(scale);
        // Fancy expansion reads the adjacent native sample at an MCU edge.
        let (mut halo_x, mut halo_y) = (0, 0);
        if side > 1 {
            for c in &d.components {
                let (h, v) = (c.horizontal_sample, c.vertical_sample);
                let block = component_block_size(side, d.h_max, d.v_max, h, v);
                if dx == 2 * h * block {
                    halo_x = 1;
                }
                if dy == 2 * v * block {
                    halo_y = 1;
                }
            }
        }
        let xc = columns.start.saturating_sub(halo_x) / dx
            ..(columns.end + halo_x).min(width).div_ceil(dx);
        let yc =
            rows.start.saturating_sub(halo_y) / dy..(rows.end + halo_y).min(height).div_ceil(dy);
        (xc, yc)
    }

    fn decode_region(
        &mut self, scale: JpegScale, columns: Range<usize>, rows: Range<usize>,
        sink: &mut StripeSink<'_>, poll: Option<&dyn Fn() -> bool>,
    ) -> Result<usize, DecodeErrors> {
        let (width, height) = self.decoder.scaled_dimensions(scale).unwrap();
        if columns.is_empty() || rows.is_empty() || columns.end > width || rows.end > height {
            return Err(DecodeErrors::FormatStatic("Invalid scaled pixel region"));
        }
        let d = &self.decoder;
        let channels = d.options.jpeg_get_out_colorspace().num_components();
        let stride = columns
            .len()
            .checked_mul(channels)
            .filter(|n| *n != 0)
            .ok_or(SIZE_ERROR)?;
        sink.check_size(stride, rows.len())?;
        let (xc, yc) = self.reconstruction_window(scale, &columns, &rows, (width, height));
        let mut target = ScaledOutput::with_window(d, scale, true, Some((xc.clone(), columns)))?;
        let mut next = rows.start;
        let mut visited = 0;
        let mut continuation = None;
        let mut cancel = d.cancel_debounced(1);
        let last_row = yc.end - 1;
        let mut next_checkpoint = match &self.index {
            Index::Sparse(s) if self.frontier.is_some() => s.next_ordinal(d.mcu_x),
            _ => usize::MAX,
        };
        for row in yc {
            target.select_stripe(row, false);
            let (start, mut stream) = self.seek(row, xc.start, continuation)?;
            let d = &mut self.decoder;
            let base = row * d.mcu_x;
            let first = base + xc.start;
            let visible_end = base + xc.end;
            let total = d.mcu_x * d.mcu_y;
            let mut end = visible_end;
            if DEFERRED && d.restart_interval != 0 {
                // Finish a touched interval before leaving it. When the next
                // row also uses it, carry the live cursor across the emission.
                let boundary = end.div_ceil(d.restart_interval) * d.restart_interval;
                if row == last_row || first + d.mcu_x >= boundary {
                    end = boundary.min(total);
                }
            }
            for ordinal in start..end {
                if cancel.is_cancelled_with_poll(poll) {
                    return Err(DecodeErrors::Cancelled);
                }
                if DEFERRED && ordinal == next_checkpoint {
                    let Index::Sparse(s) = &mut self.index else {
                        unreachable!()
                    };
                    let cursor = d.region_cursor(&stream, ordinal)?;
                    s.push(cursor.checkpoint, &cursor.predictions[..d.components.len()]);
                    self.frontier = Some(cursor);
                    next_checkpoint = s.next_ordinal(d.mcu_x);
                }
                let output = if (first..visible_end).contains(&ordinal) {
                    Some((&mut target, ordinal - first, row))
                } else {
                    None
                };
                d.indexed_mcu(&mut stream, ordinal, output)?;
                // Sparse cursors store only real entropy and marker lookahead.
                // EOF without a marker already proves this immutable input truncated.
                if DEFERRED && stream.overread_by() != 0 && stream.marker().is_none() {
                    return Err(DecodeErrors::ExhaustedData);
                }
            }
            if DEFERRED && end == total {
                if self.frontier.is_some() {
                    d.finish_indexed_scan(&mut stream)?;
                    self.frontier = None;
                } else if d.restart_interval != 0 {
                    // The marker scan already parsed this immutable trailer.
                    crate::mcu_prog::get_marker(&mut d.stream, &mut stream, true)?;
                }
            } else if DEFERRED && self.frontier.as_ref().is_some_and(|f| f.next < end) {
                self.frontier = Some(d.region_cursor(&stream, end)?);
            }
            visited += end - start;
            continuation = Some((end, stream));
            let ready = target.ready_rows(height).min(rows.end);
            if ready > next {
                sink.pack(&mut target, d, next..ready, stride)?;
                next = ready;
            }
        }
        if next != rows.end {
            return Err(DecodeErrors::FormatStatic("Incomplete indexed JPEG region"));
        }
        Ok(visited)
    }
}

const SIZE_ERROR: DecodeErrors = DecodeErrors::FormatStatic("Indexed JPEG region size overflow");

#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn restart_offsets_widen_at_the_first_unrepresentable_position() {
    let mut offsets = Offsets::Small(Vec::new());
    let last = u32::MAX as usize;
    for pos in [17, last, last + 128] {
        offsets.push(pos);
    }
    assert_eq!(
        [offsets.get(0), offsets.get(1), offsets.get(2)],
        [17, last, last + 128]
    );
}

#[cfg(test)]
#[test]
fn sparse_layout_bounds_heap_allocation() {
    for components in 1..=4 {
        for (width, height) in [(19_866usize, 28_087usize), (65_535, 65_535)] {
            let layout = SparseIndex::new(width.div_ceil(8), height.div_ceil(8), components, false);
            assert!(layout.allocation_bytes() <= MAX_SPARSE_BYTES);
        }
    }
    let layout = SparseIndex::new(8185usize.div_ceil(8), 13_780usize.div_ceil(8), 3, false);
    assert_eq!(layout.column_interval, 32);
}
