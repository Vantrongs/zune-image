//! Strict random access to packed rows of an immutable progressive JPEG.
use alloc::vec::Vec;
use core::mem::size_of;

use super::{Components, JpegDecoder, ScanlineReadStatus, ScanlineState, DCT_BLOCK_SIZE};
use crate::errors::DecodeErrors;
use crate::strip::StripCheckpoints;
use crate::{CancelCheck, SampleRatios};
use zune_core::bytestream::ZByteReaderTrait;
use zune_core::colorspace::ColorSpace;

/// A seekable, finite progressive Huffman source at one fixed output scale.
///
/// Construction parses the scan directory through EOI. Only decoding the last
/// strip validates all entropy. The reader must keep returning the same bytes.
/// Call [Self::release_workspace] between batches to retain just the index.
pub struct ProgressiveStripIndex<T> {
    decoder: JpegDecoder<T>,
    history: StripCheckpoints,
    strip_rows: usize,
    deferred: usize,
    halo: usize,
}

impl<T: ZByteReaderTrait> JpegDecoder<T> {
    /// Check progressive strip eligibility without consuming the decoder.
    /// Checks header precision and layout without validating the entropy stream.
    pub fn can_index_progressive(&mut self) -> Result<bool, DecodeErrors> {
        self.read_index_headers()?;
        if !self.is_progressive
            || self.is_arithmetic
            || self.is_dnl_image()
            || self.info.pixel_density != 8
        {
            return Ok(false);
        }
        if self.components.len() == 1 {
            return Ok(true);
        }
        let (h, v) = self.scanline_sampling().unwrap();
        if let Some(scale) = self.options.jpeg_get_scale() {
            let side = DCT_BLOCK_SIZE * scale.numerator() / scale.denominator();
            return Ok(!crate::scaled::requires_full_planes(self, side, h, v));
        }
        if self.options.jpeg_get_out_colorspace() == ColorSpace::Luma {
            // Native luma reads the first component without upsampling.
            let first = &self.components[0];
            return Ok(first.horizontal_sample == h && first.vertical_sample == v);
        }
        Ok(self
            .components
            .iter()
            .all(|c| h % c.horizontal_sample == 0 && v % c.vertical_sample == 0))
    }

    /// Check whether the headers allow a progressive index with at least one
    /// checkpoint boundary. Short images can still use [Self::into_progressive_index].
    /// Whether a checkpoint fits the budget also depends on the scan count.
    /// See [ProgressiveStripIndex::max_checkpoint_bytes] after construction.
    pub fn can_checkpoint_progressive(&mut self) -> Result<bool, DecodeErrors> {
        if !self.can_index_progressive()? {
            return Ok(false);
        }
        let (_, v) = self.scanline_sampling().unwrap();
        let strips = usize::from(self.height()).div_ceil(DCT_BLOCK_SIZE * v);
        Ok(StripCheckpoints::boundary_count(strips) != 0)
    }

    /// Build a strict progressive row reader. The budget limits additional
    /// checkpoint storage, excluding the fixed directory and working buffers.
    /// Boundaries start eight strips apart and thin as the budget fills.
    /// Zero permits replay from the scan starts only.
    ///
    /// Returns `Ok(None)` for sequential, arithmetic, 12-bit, DNL, unsupported
    /// native sampling and reduced layouts requiring full planes.
    /// Arithmetic headers require the `arith` feature.
    /// Check [Self::can_index_progressive] first to keep unsupported sources.
    pub fn into_progressive_index(
        mut self, checkpoint_budget: usize,
    ) -> Result<Option<ProgressiveStripIndex<T>>, DecodeErrors> {
        if !self.can_index_progressive()? {
            return Ok(None);
        }
        self.set_options(self.options.set_strict_mode(true));
        // Validate the first SOS against initial precision even after a prior decode.
        for c in &mut self.components {
            c.progressive_bits.fill(-1);
        }
        self.validated_first_scan()?;
        let skip_metadata = self.skip_indexed_trailer_metadata;
        self.scanline_output_complete().start_inner(skip_metadata)?;
        let scale = self.options.jpeg_get_scale();
        let side = scale.map_or(DCT_BLOCK_SIZE, |s| {
            DCT_BLOCK_SIZE * s.numerator() / s.denominator()
        });
        self.scan_state = None;
        self.marker_body_scratch = Vec::new();
        self.release_reconstruction_buffers();
        let index = self.scanline_state.indexed.as_ref().unwrap();
        let history = StripCheckpoints::new(index, self.mcu_y, checkpoint_budget);
        let strip_rows = side * self.v_max;
        Ok(Some(ProgressiveStripIndex {
            decoder: self,
            history,
            strip_rows,
            deferred: 0,
            halo: 0,
        }))
    }
}

impl<T: ZByteReaderTrait> ProgressiveStripIndex<T> {
    /// Width and height in output pixels.
    #[must_use]
    pub fn dimensions(&self) -> (usize, usize) {
        self.decoder.output_dimensions().unwrap()
    }

    /// Bytes per tightly packed output row.
    #[must_use]
    pub fn output_row_bytes(&self) -> usize {
        self.dimensions().0
            * self
                .decoder
                .options
                .jpeg_get_out_colorspace()
                .num_components()
    }

    /// Offset just after EOI once all strips have passed strict validation.
    /// A new traversal clears this until it reaches the final strip again.
    #[must_use]
    pub fn eoi_offset(&self) -> Option<usize> {
        self.decoder.eoi_offset()
    }

    /// Replace the cooperative cancellation check for subsequent reads.
    pub fn set_cancel(&mut self, cancel: impl CancelCheck + 'static) {
        self.decoder.set_cancel(cancel);
    }

    /// Heap capacity charged to the checkpoint budget, including unused slots.
    #[must_use]
    pub fn checkpoint_bytes(&self) -> usize {
        self.history.bytes()
    }

    /// Maximum checkpoint storage in bytes for this image and budget, excluding
    /// the fixed directory. Zero means no checkpoint can be stored.
    #[must_use]
    pub fn max_checkpoint_bytes(&self) -> usize {
        self.history.max_bytes()
    }

    /// Decoder-owned heap bytes including metadata, tables, checkpoints and
    /// live workspace. Excludes the inline value, reader, cancellation callback
    /// and allocator overhead.
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        let d = &self.decoder;
        let state = &d.scanline_state;
        let index = state.indexed.as_ref().unwrap();
        let samples = d
            .components
            .iter()
            .map(|c| {
                c.raw_coeff.capacity()
                    + c.row.capacity()
                    + c.row_up.capacity()
                    + c.first_row_upsample_dest.capacity()
                    + c.upsample_dest.capacity()
            })
            .sum::<usize>()
            + d.upsampler_scratch.capacity();
        d.metadata_bytes()
            + d.components.capacity() * size_of::<Components>()
            + index.index_bytes()
            + index.block_bytes()
            + self.history.directory_bytes()
            + self.checkpoint_bytes()
            + samples * size_of::<i16>()
            + state.staging.capacity()
            + state.scaled.as_ref().map_or(0, |s| s.heap_bytes())
    }

    /// Scanline workspace bound including possible checkpoint growth. As for
    /// [super::ScanlineDecodeSession::workspace_bytes], metadata is excluded.
    #[must_use]
    pub fn workspace_bytes(&self) -> Option<usize> {
        self.decoder
            .scanline_workspace_bytes()?
            .checked_add(self.history.directory_bytes())?
            .checked_add(self.max_checkpoint_bytes())
    }

    /// Release coefficient, upsampling, staging and reduced output planes.
    /// The next read can still use any committed checkpoint.
    pub fn release_workspace(&mut self) {
        let state = &mut self.decoder.scanline_state;
        *state = ScanlineState {
            indexed: state.indexed.take(),
            started: true,
            finite: true,
            ..ScanlineState::default()
        };
        let index = state.indexed.as_mut().unwrap();
        index.release_blocks();
        self.history.restore(index, 0);
        self.decoder.release_reconstruction_buffers();
    }

    /// Fill whole packed rows beginning at `first` in output coordinates.
    /// On error discard the destination. A retry uses only committed strips.
    pub fn read_rows(&mut self, first: usize, output: &mut [u8]) -> Result<(), DecodeErrors> {
        self.read_rows_inner(first, output, None)
    }

    /// Like [Self::read_rows], with an additional borrowed cancellation check
    /// before decoding and at strip boundaries, including while skipping rows.
    /// Cancellation leaves committed checkpoints available for a retry.
    pub fn read_rows_with_poll(
        &mut self, first: usize, output: &mut [u8], is_cancelled: &dyn Fn() -> bool,
    ) -> Result<(), DecodeErrors> {
        self.read_rows_inner(first, output, Some(is_cancelled))
    }

    // Inline through read_forward so read_rows has no optional poll branch per strip.
    #[inline(always)]
    fn read_rows_inner(
        &mut self, first: usize, output: &mut [u8], poll: Option<&dyn Fn() -> bool>,
    ) -> Result<(), DecodeErrors> {
        let stride = self.output_row_bytes();
        let height = self.dimensions().1;
        if stride == 0
            || output.is_empty()
            || output.len() % stride != 0
            || first >= height
            || output.len() / stride > height - first
        {
            return Err(DecodeErrors::FormatStatic("Invalid progressive row range"));
        }
        let result = self.read_forward(first, output, stride, poll);
        if result.is_err() {
            self.decoder.eoi_offset = None;
            self.release_workspace();
        }
        result
    }

    fn seek(&mut self, first: usize) {
        let strip = self
            .history
            .nearest(first.saturating_sub(self.halo) / self.strip_rows);
        let boundary = strip * self.strip_rows;
        let state = &mut self.decoder.scanline_state;
        if state.output_scanline == 0 {
            self.decoder.eoi_offset = None;
        }
        if first >= state.output_scanline && boundary <= state.output_scanline {
            return;
        }
        self.history.restore(state.indexed.as_mut().unwrap(), strip);
        state.staged_row = 0;
        state.staged_rows = 0;
        state.source_complete = false;
        state.next_mcu_stripe = strip;
        state.output_scanline = boundary.saturating_sub(self.deferred);
        self.decoder.eoi_offset = None;
        if let Some(scaled) = &mut state.scaled {
            scaled.complete = false;
        }
        if strip != 0 && self.decoder.options.jpeg_get_scale().is_none() {
            self.decoder.set_upsampling();
        }
    }

    #[inline(always)]
    fn read_forward(
        &mut self, first: usize, mut output: &mut [u8], stride: usize, poll: Option<&dyn Fn() -> bool>,
    ) -> Result<(), DecodeErrors> {
        let check_cancelled = |decoder: &JpegDecoder<T>| {
            decoder.check_cancelled()?;
            if poll.is_some_and(|f| f()) {
                return Err(DecodeErrors::Cancelled);
            }
            Ok(())
        };
        check_cancelled(&self.decoder)?;
        self.seek(first);
        let mut session = self.decoder.scanline_output_complete();
        while !output.is_empty() {
            let before = session.decoder.scanline_state.next_mcu_stripe;
            let skip = first.saturating_sub(session.output_scanline());
            let status = if skip > 0 {
                session.skip_scanlines(skip)?
            } else {
                session.read_scanlines(output, stride)?
            };
            let ScanlineReadStatus::RowsProcessed { rows } = status else {
                return Err(DecodeErrors::ExhaustedData);
            };
            if skip == 0 {
                output = &mut output[rows * stride..];
            }
            let d = &session.decoder;
            let state = &d.scanline_state;
            let next = state.next_mcu_stripe;
            if next == before {
                continue;
            }
            check_cancelled(d)?;
            if next == d.mcu_y {
                continue;
            }
            if next == 1 {
                // Native V/HV holds a whole sample group, scaled output
                // can hold one row. Only the first new output row blends
                // with the previous strip. Never expose either on restore.
                let emitted = state.output_scanline + state.staged_rows - state.staged_row;
                self.deferred =
                    self.strip_rows
                        .checked_sub(emitted)
                        .ok_or(DecodeErrors::FormatStatic(
                            "Invalid progressive strip height",
                        ))?;
                self.halo = usize::from(if let Some(scaled) = &state.scaled {
                    scaled.needs_previous_row()
                } else {
                    d.options.jpeg_get_out_colorspace() != ColorSpace::Luma
                        && d.components
                            .iter()
                            .any(|c| matches!(c.sample_ratio, SampleRatios::V | SampleRatios::HV))
                });
            }
            self.history.record(state.indexed.as_ref().unwrap(), next);
        }
        Ok(())
    }
}
