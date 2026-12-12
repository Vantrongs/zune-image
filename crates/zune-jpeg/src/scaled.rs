/*
 * Copyright (c) 2026.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

//! Reduced-IDCT decoding with coded and decoded geometry kept separate.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use zune_core::bytestream::ZByteReaderTrait;

use crate::decoder::{IDCTPtr, McuDecodeOutput, MAX_COMPONENTS};
use crate::errors::DecodeErrors;
use crate::idct::scalar::{
    idct_scaled_10x10, idct_scaled_12x12, idct_scaled_14x14, idct_scaled_1x1, idct_scaled_2x2,
    idct_scaled_3x3, idct_scaled_4x4, idct_scaled_5x5, idct_scaled_6x6, idct_scaled_7x7
};
use crate::worker::color_convert;
use crate::{JpegDecoder, JpegScale};

pub(crate) struct ScaledDecodeState {
    scale: JpegScale,
    output: ScaledOutput,
    complete: bool,
    eoi_offset: Option<usize>,
}

impl<T: ZByteReaderTrait> JpegDecoder<T> {
    /// Reduced width and height, each rounded up from the coded dimensions.
    ///
    /// Returns `None` if headers or nonzero dimensions are unavailable, or for
    /// reduced scales on images whose height is declared after SOS.
    /// This does not select an output mode or change coded metadata.
    #[must_use]
    pub fn scaled_dimensions(&self, scale: JpegScale) -> Option<(usize, usize)> {
        if !self.headers_decoded
            || self.info.width == 0
            || self.info.height == 0
            || (scale != JpegScale::Full && self.scan_starts_with_unknown_height())
        {
            return None;
        }
        Some((
            (usize::from(self.info.width) * scale.numerator()).div_ceil(scale.denominator()),
            (usize::from(self.info.height) * scale.numerator()).div_ceil(scale.denominator())
        ))
    }

    /// Required packed reduced-output bytes for the current output colorspace.
    ///
    /// Returns `None` until dimensions are known, or if the size overflows.
    #[must_use]
    pub fn scaled_output_buffer_size(&self, scale: JpegScale) -> Option<usize> {
        let (width, height) = self.scaled_dimensions(scale)?;
        width
            .checked_mul(height)?
            .checked_mul(self.options.jpeg_get_out_colorspace().num_components())
    }

    /// Decode a complete reduced frame into packed pixels.
    ///
    /// A short buffer is rejected before decoding. Bytes beyond
    /// [`Self::scaled_output_buffer_size`] are untouched. Enable
    /// [`Self::set_incremental_mode`] for growing input and retry with the same
    /// scale: reduced planes and entropy checkpoints survive recoverable scan
    /// EOF, without publishing partial pixels. Successful calls with the same
    /// scale copy the cached frame without decoding the input again.
    ///
    /// Changing scale, changing options, or switching between scaled and
    /// full-size/raw/scanline output discards the previous output sequence and
    /// replays from scan start. The explicit ratio takes precedence over the
    /// scale in `DecoderOptions` for this call only. Coded metadata is unchanged.
    /// Reduced output does not publish packed progress or progressive previews.
    /// [`JpegScale::Full`] uses full-size decoding and its normal progress reporting.
    pub fn decode_scaled_into(
        &mut self, scale: JpegScale, output: &mut [u8]
    ) -> Result<(), DecodeErrors> {
        if scale == JpegScale::Full {
            self.decode_headers()?;
            return self.decode_full_into(output);
        }
        // A short buffer leaves a row session resumable, even if its final
        // stripe has already validated EOI.
        if !self.has_active_row_output() {
            self.eoi_offset = None;
        }
        self.pixels_decoded = 0;
        self.pixels_decoded_full = false;
        self.progressive_displayed_scans = 0;
        self.decode_headers()?;
        let length = self
            .scaled_output_buffer_size(scale)
            .ok_or(Self::SCALED_OUTPUT_SIZE_ERROR)?;
        if output.len() < length {
            return Err(DecodeErrors::TooSmallOutput(length, output.len()));
        }
        self.abort_raw_pull_sequence();
        self.abort_scanline_sequence();
        let mut state = match self.scaled_output.take() {
            Some(state) if state.scale == scale => state,
            _ => {
                self.clear_scan_checkpoints();
                Box::new(ScaledDecodeState {
                    scale,
                    output: ScaledOutput::new(self, scale, false)?,
                    complete: false,
                    eoi_offset: None,
                })
            }
        };
        let result = (|| {
            if !state.complete {
                self.prepare_for_scan_decode()?;
                self.decode_mcu_output_with_success_cleanup(&mut McuDecodeOutput::Scaled(
                    &mut state.output
                ))?;
                state.eoi_offset = self.eoi_offset.take();
                state.complete = true;
            }
            state.output.pack(
                self,
                &mut output[..length],
                0,
                state.output.width * self.options.jpeg_get_out_colorspace().num_components(),
            )
        })();
        self.pixels_decoded = 0;
        self.pixels_decoded_full = false;
        self.progressive_displayed_scans = 0;
        if result.is_ok() {
            self.eoi_offset = state.eoi_offset;
        }
        self.scaled_output = Some(state);
        result
    }

    pub(crate) const SCALED_OUTPUT_SIZE_ERROR: DecodeErrors =
        DecodeErrors::FormatStatic("scaled output size overflow or unknown image dimensions");

    pub(crate) fn abort_scaled_sequence(&mut self) {
        if self.scaled_output.take().is_some() {
            self.clear_scan_checkpoints();
        }
    }
}

pub(crate) struct ScaledOutput {
    pub(crate) stripe: Option<usize>,
    pub(crate) complete: bool,
    stripe_height: usize,
    pub(crate) full_planes: bool,
    rows: [Vec<i16>; MAX_COMPONENTS],
    width:  usize,
    first_pixel: usize,
    planes: Vec<ScaledPlane>
}

struct ScaledPlane {
    width:             usize,
    height:            usize,
    stride:            usize,
    strip_rows:        usize,
    origin:            usize,
    block_size:        usize,
    horizontal_expand: usize,
    vertical_expand:   usize,
    fancy:             bool,
    fancy_horizontal:  bool,
    transform:         IDCTPtr,
    samples:           Vec<i16>
}

pub(crate) fn component_block_size(
    minimum: usize, h_max: usize, v_max: usize, horizontal: usize, vertical: usize,
) -> usize {
    let mut side = minimum;
    // At half scale a 4:2:0 chroma block can reconstruct all eight samples.
    while side < 8
        && (h_max * minimum) % (horizontal * side * 2) == 0
        && (v_max * minimum) % (vertical * side * 2) == 0
    {
        side *= 2;
    }
    side
}

// Packed conversion uses integer expansion. At a fractional ratio it reads
// ahead of the nominal output stripe and clamps to the component's last row.
pub(crate) fn requires_full_planes<T: ZByteReaderTrait>(
    decoder: &JpegDecoder<T>, minimum: usize, h: usize, v: usize,
) -> bool {
    decoder.components.len() > 1 && decoder.components.iter().any(|c| {
        let side = component_block_size(minimum, h, v, c.horizontal_sample, c.vertical_sample);
        (v * minimum) % (c.vertical_sample * side) != 0
    })
}

impl ScaledOutput {
    pub(crate) fn new<T: ZByteReaderTrait>(
        decoder: &JpegDecoder<T>, scale: JpegScale, stripes: bool
    ) -> Result<Self, DecodeErrors> {
        Self::with_window(decoder, scale, stripes, None)
    }

    /// The window contains MCU columns (including filter neighbors) and the
    /// exact output pixel columns to pack. Plane coordinates are local to it.
    pub(crate) fn with_window<T: ZByteReaderTrait>(
        decoder: &JpegDecoder<T>, scale: JpegScale, stripes: bool,
        window: Option<(Range<usize>, Range<usize>)>
    ) -> Result<Self, DecodeErrors> {
        let width = usize::from(decoder.info.width);
        let height = usize::from(decoder.info.height);
        if width == 0 || height == 0 {
            return Err(DecodeErrors::FormatStatic(
                "scaled decoding requires known image dimensions"
            ));
        }
        let minimum = 8 * scale.numerator() / scale.denominator();
        let h_max = decoder
            .components
            .iter()
            .map(|c| c.horizontal_sample)
            .max()
            .ok_or(DecodeErrors::FormatStatic("scaled image has no components"))?;
        let v_max = decoder
            .components
            .iter()
            .map(|c| c.vertical_sample)
            .max()
            .ok_or(DecodeErrors::FormatStatic("scaled image has no components"))?;
        let normalize_gray = stripes && decoder.components.len() == 1;
        let (h_max, v_max) = if normalize_gray { (1, 1) } else { (h_max, v_max) };
        let full_planes = !stripes || requires_full_planes(decoder, minimum, h_max, v_max);
        let output_width = (width * scale.numerator()).div_ceil(scale.denominator());
        let (columns, pixels) =
            window.unwrap_or_else(|| (0..width.div_ceil(h_max * 8), 0..output_width));
        let first_pixel = pixels.start - columns.start * h_max * minimum;
        let mut planes = Vec::with_capacity(decoder.components.len());
        for component in &decoder.components {
            let (horizontal, vertical) = if normalize_gray {
                (1, 1)
            } else {
                (component.horizontal_sample, component.vertical_sample)
            };
            let block_size = component_block_size(minimum, h_max, v_max, horizontal, vertical);
            let transform = match block_size {
                1 => idct_scaled_1x1,
                2 => idct_scaled_2x2,
                3 => idct_scaled_3x3,
                4 => idct_scaled_4x4,
                5 => idct_scaled_5x5,
                6 => idct_scaled_6x6,
                7 => idct_scaled_7x7,
                8 => decoder.idct_func,
                10 => idct_scaled_10x10,
                12 => idct_scaled_12x12,
                14 => idct_scaled_14x14,
                _ => unreachable!()
            };
            let stride = columns.len() * horizontal * block_size;
            let plane_width = (width * horizontal * block_size).div_ceil(h_max * 8);
            let strip_count = height.div_ceil(v_max * 8);
            let rows =
                (if full_planes { strip_count } else { strip_count.min(2) }) * vertical * block_size;
            let length = stride
                .checked_mul(rows)
                .ok_or(DecodeErrors::FormatStatic("scaled component size overflow"))?;
            planes.push(ScaledPlane {
                width: plane_width - columns.start * horizontal * block_size,
                height: (height * vertical * block_size).div_ceil(v_max * 8),
                stride,
                strip_rows: vertical * block_size,
                origin: 0,
                block_size,
                horizontal_expand: h_max * minimum / (horizontal * block_size),
                vertical_expand: v_max * minimum / (vertical * block_size),
                fancy: minimum > 1,
                fancy_horizontal: minimum > 1 && plane_width > 2,
                transform,
                samples: vec![128; length]
            });
        }
        Ok(Self {
            stripe: stripes.then_some(0),
            complete: false,
            full_planes,
            stripe_height: v_max * minimum,
            rows: core::array::from_fn(|_| vec![0; pixels.len().div_ceil(16) * 16]),
            width: pixels.len(),
            first_pixel,
            planes
        })
    }

    pub(crate) fn select_stripe(&mut self, stripe: usize, clear_unwritten: bool) {
        let reuse = stripe >= 2 && self.stripe != Some(stripe);
        self.stripe = Some(stripe);
        if self.full_planes { return; }
        for plane in &mut self.planes {
            plane.origin = (stripe & !1) * plane.strip_rows;
            if reuse && clear_unwritten {
                let length = plane.strip_rows * plane.stride;
                let start = (stripe % 2) * length;
                plane.samples[start..start + length].fill(128);
            }
        }
    }

    #[inline]
    fn plane_mut(&mut self, component: usize) -> Result<&mut ScaledPlane, DecodeErrors> {
        self.planes
            .get_mut(component)
            .ok_or(DecodeErrors::FormatStatic(
                "invalid scaled output component",
            ))
    }

    #[inline]
    pub(crate) fn dc_sample_mut(
        &mut self, component: usize, x: usize, y: usize,
    ) -> Result<Option<&mut i16>, DecodeErrors> {
        let plane = self.plane_mut(component)?;
        if plane.block_size != 1 {
            return Ok(None);
        }
        let offset = plane.block_offset(x, y)?;
        Ok(Some(&mut plane.samples[offset]))
    }

    pub(crate) fn write_block(
        &mut self, component: usize, x: usize, y: usize, coefficients: &[i32; 64]
    ) -> Result<(), DecodeErrors> {
        let plane = self.plane_mut(component)?;
        let offset = plane.block_offset(x, y)?;
        // Full-size chroma IDCTs may mutate their input. Keep the entropy
        // decoder's sparse scratch coefficients intact on every backend.
        let mut coefficients = *coefficients;
        (plane.transform)(
            &mut coefficients,
            &mut plane.samples[offset..],
            plane.stride
        );
        Ok(())
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        let samples = self.planes.iter().map(|p| p.samples.capacity()).sum::<usize>()
            + self.rows.iter().map(Vec::capacity).sum::<usize>();
        core::mem::size_of::<Self>()
            + self.planes.capacity() * core::mem::size_of::<ScaledPlane>()
            + samples * core::mem::size_of::<i16>()
    }

    pub(crate) fn needs_previous_row(&self) -> bool {
        self.planes.iter().any(|p| {
            p.vertical_expand == 2 && match p.horizontal_expand {
                1 => p.fancy,
                2 => p.fancy_horizontal,
                _ => false,
            }
        })
    }

    pub(crate) fn ready_rows(&self, height: usize) -> usize {
        let end = (self.stripe.unwrap() + 1) * self.stripe_height;
        if end >= height {
            return height;
        }
        if self.full_planes {
            let strips = self.stripe.unwrap() + 1;
            return self.planes.iter().fold(end, |ready, plane| {
                let rows = strips * plane.strip_rows;
                if rows >= plane.height { return ready; }
                let defer = usize::from(plane.fancy && plane.vertical_expand == 2);
                ready.min(rows * plane.vertical_expand - defer)
            });
        }
        let defer = self
            .planes
            .iter()
            .any(|p| p.fancy && p.vertical_expand == 2);
        end - usize::from(defer)
    }

    pub(crate) fn pack<T: ZByteReaderTrait>(
        &mut self, decoder: &JpegDecoder<T>, output: &mut [u8], first_row: usize, stride: usize
    ) -> Result<(), DecodeErrors> {
        let padded_width = self.width.div_ceil(16) * 16;
        let rows = &mut self.rows;
        let output_colorspace = decoder.options.jpeg_get_out_colorspace();
        let row_bytes = self.width * output_colorspace.num_components();
        let mut cancel = decoder.cancel_debounced(self.width.div_ceil(8));
        for (y, row) in output.chunks_exact_mut(stride).enumerate() {
            let y = first_row + y;
            let row = &mut row[..row_bytes];
            if self.stripe.is_none() && cancel.is_cancelled() {
                return Err(DecodeErrors::Cancelled);
            }
            for (plane, samples) in self.planes.iter().zip(rows.iter_mut()) {
                plane.reconstruct_row(y, self.first_pixel, &mut samples[..self.width]);
                let edge = samples[self.width - 1];
                samples[self.width..].fill(edge);
            }
            color_convert(
                &core::array::from_fn(|index| rows[index].as_slice()),
                decoder.color_convert_16,
                decoder.input_colorspace,
                output_colorspace,
                row,
                self.width,
                padded_width
            )?;
        }
        Ok(())
    }
}

impl ScaledPlane {
    fn block_offset(&self, x: usize, y: usize) -> Result<usize, DecodeErrors> {
        let side = self.block_size;
        let Some(row) = (y * side).checked_sub(self.origin) else {
            return Err(DecodeErrors::FormatStatic(
                "scaled block precedes current stripe",
            ));
        };
        let start = row.checked_mul(self.stride);
        match start {
            Some(start) if start < self.samples.len() && x < self.stride / side => {
                Ok(start + x * side)
            }
            _ => Err(DecodeErrors::FormatStatic("scaled block outside component")),
        }
    }

    fn row_offset(&self, y: usize) -> usize {
        let y = y.min(self.height - 1);
        if y >= self.origin {
            (y - self.origin) * self.stride
        } else {
            // The previous stripe occupies the second half after a wrap.
            (2 * self.strip_rows - (self.origin - y)) * self.stride
        }
    }

    fn row(&self, y: usize) -> &[i16] {
        let start = self.row_offset(y);
        &self.samples[start..start + self.width.min(self.stride)]
    }

    fn reconstruct_row(&self, y: usize, first: usize, out: &mut [i16]) {
        let source_y = y / self.vertical_expand;
        let current = self.row(source_y);
        let last = current.len() - 1;
        let adjacent =
            || self.row(if y % 2 == 0 { source_y.saturating_sub(1) } else { source_y + 1 });
        match (self.horizontal_expand, self.vertical_expand) {
            (2, 1) if self.fancy_horizontal => {
                expand_row_2x::<2>(out, first, last, [1, 2], |x| current[x]);
            }
            (2, 2) if self.fancy_horizontal => {
                let other = adjacent();
                expand_row_2x::<4>(out, first, last, [8, 7], |x| 3 * current[x] + other[x]);
            }
            (1, 2) if self.fancy => {
                let other = adjacent();
                let bias = if y % 2 == 0 { 1 } else { 2 };
                for (x, pixel) in (first..).zip(out) {
                    let x = x.min(last);
                    *pixel = (3 * current[x] + other[x] + bias) >> 2;
                }
            }
            (1, _) => {
                let start = first.min(last);
                let width = out.len().min(current.len() - start);
                out[..width].copy_from_slice(&current[start..start + width]);
                out[width..].fill(current[last]);
            }
            (expand, _) => {
                for (x, pixel) in (first..).zip(out) {
                    *pixel = current[(x / expand).min(last)];
                }
            }
        }
    }
}

// Consecutive source samples share the odd output on the left and the even
// output on the right. In 4:2:0, sample includes the unrounded vertical blend.
#[inline]
fn expand_row_2x<const SHIFT: u32>(
    mut out: &mut [i16], first: usize, last: usize, [even, odd]: [i16; 2],
    sample: impl Fn(usize) -> i16,
) {
    let mut x = (first / 2).min(last);
    let mut left = sample(x);
    if first % 2 == 0 {
        let previous = sample((first / 2).saturating_sub(1).min(last));
        out[0] = (3 * left + previous + even) >> SHIFT;
        out = &mut out[1..];
    }
    let mut pairs = out.chunks_exact_mut(2);
    for pair in &mut pairs {
        x = (x + 1).min(last);
        let right = sample(x);
        pair[0] = (3 * left + right + odd) >> SHIFT;
        pair[1] = (3 * right + left + even) >> SHIFT;
        left = right;
    }
    if let [pixel] = pairs.into_remainder() {
        *pixel = (3 * left + sample((x + 1).min(last)) + odd) >> SHIFT;
    }
}
